"""Parallel execution adapter; scientific gima3d_next/gima3d_fixed are unchanged.

One active process per role is supported. Drive/FUSE does not provide a reliable
distributed lock: never start the SAME role in two Colab runtimes. Locks are not
automatically stolen. --recover-lock-token is only for a confirmed stopped job.
Original sequential results are preserved and are not implicitly adopted.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import time
import uuid

VERSION = 'GIMA3D_parallel_v1.0.0'
# 旧完了記録の形式版は維持し、別担当間の照合方針だけを明示して改訂する。
RUNTIME_COMPATIBILITY_POLICY = 'independent_workers_supported_python_312_313_fixed_packages_v1'
CORE_PACKAGE_VERSIONS = {'numpy': '2.3.5', 'torch': '2.9.1', 'sklearn': '1.8.0',
                         'xgboost': '2.1.4', 'rdkit': '2026.09.2', 'networkx': '3.7'}
ROLE_TARGETS = {'train_A': ['mu', 'gap', 'Cv'], 'train_B': ['alpha', 'U0'], 'stress': []}
ALL_TARGETS = ['mu', 'alpha', 'gap', 'U0', 'Cv']
MODEL_FAMILIES = {'xgboost', 'residual_flat', 'residual_block'}
LIGHT_SUFFIXES = {'.json', '.csv', '.html', '.png', '.svg', '.md', '.py', '.txt'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial.' + uuid.uuid4().hex)
    try:
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def under(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, '不正な相対パスです: ' + str(relative))
    path = (root / rel).resolve()
    require(path.is_relative_to(root), '保存先の外を指すパスです: ' + str(relative))
    return path


@contextlib.contextmanager
def role_lock(root, recover_token=None):
    """Local O_EXCL guard plus explicit human recovery; no distributed guarantee."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    lock = root / 'parallel.lock.json'
    if recover_token is not None and not lock.is_file():
        print('回復対象のロックはないため通常開始します。', flush=True)
    if recover_token is not None and lock.is_file():
        old = read_json(lock)
        require(old.get('token') == recover_token, 'ロック回復トークンが一致しません。')
        if old.get('host') == socket.gethostname():
            try:
                os.kill(int(old['pid']), 0)
            except ProcessLookupError:
                pass
            except (PermissionError, OSError):
                raise RuntimeError('元の処理の停止を確認できないため、ロックを解除できません。')
            else:
                raise RuntimeError('同じ環境で元の処理が動作中です。ロックは解除しません。')
        archive = root / ('recovered_lock_' + str(time.time_ns()) + '.json')
        lock.replace(archive)
    record = {'token': uuid.uuid4().hex, 'host': socket.gethostname(), 'pid': os.getpid(),
              'created_unix': time.time(), 'role_directory': str(root.resolve())}
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        try:
            token = read_json(lock).get('token', '(読取不能)')
        except (OSError, ValueError):
            token = '(読取不能)'
        raise RuntimeError('同じ役割のロックがあります。別のランタイムで同じ役割を起動しないでください。'
                           '元の処理が停止済みの場合だけ、parallel.lock.json の token を回復欄へ指定してください。'
                           f'\nロック: {lock}\n回復 token: {token}') from None
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False); stream.flush(); os.fsync(stream.fileno())
    try:
        yield record
    finally:
        if lock.is_file() and read_json(lock).get('token') == record['token']:
            lock.unlink()


def scientific_identity(identity):
    return {k: v for k, v in identity.items() if k != 'software'}


def scientific_receipt(receipt):
    # Separate workers retain their full runtime receipts. Only this comparison
    # follows the already supported Python 3.12/3.13 compatibility policy.
    result = copy.deepcopy({k: v for k, v in receipt.items() if k != 'input_dir'})
    adapter = result.get('input_adapter')
    if adapter is not None:
        require(isinstance(adapter, dict), '入力adapterの記録が辞書ではありません。')
        runtime = adapter.get('current_execution', {}).get('runtime')
        require(isinstance(runtime, dict), '入力adapterの実行環境がありません。')
        version = runtime.get('python')
        require(isinstance(version, str) and re.fullmatch(r'3\.(12|13)\.\d+', version) is not None,
                '別担当の入力adapterはPython 3.12/3.13のみ対応します: ' + repr(version))
        runtime['python'] = 'supported_python_3.12_or_3.13'
    return result


def compatible_software(software):
    """別担当間だけの照合。同一担当の再開では完全なidentity照合を維持する。

    配布Notebookが対応するPython 3.12/3.13は別プロセスで使用できる。
    数値ライブラリ版は固定し、Python・GPUの実際の版も元記録に残す。
    この照合はビット単位の数値一致を保証するものではない。
    """
    require(isinstance(software, dict), '環境記録が辞書ではありません。')
    value = copy.deepcopy(software)
    version = value.get('python')
    require(isinstance(version, str) and re.fullmatch(r'3\.(12|13)\.\d+', version) is not None,
            '別担当間の照合は配布版のPython 3.12/3.13のみ対応します: ' + repr(version))
    value['python'] = 'supported_python_3.12_or_3.13'
    for key in ('cuda_runtime', 'cuda_available', 'gpu_name'):
        value.pop(key, None)
    if 'torch' in value:
        value['torch'] = str(value['torch']).split('+', 1)[0]
    wrong = {k: {'recorded': value.get(k), 'required': v}
             for k, v in CORE_PACKAGE_VERSIONS.items() if value.get(k) != v}
    require(not wrong, '配布版の固定ライブラリと一致しません: ' + json.dumps(wrong, ensure_ascii=False))
    return value


def check_software_pair(left, right, left_label, right_label):
    """許容差と実際の差を記録し、非互換時は項目別の値を表示する。"""
    require(isinstance(left, dict) and isinstance(right, dict), '環境記録がありません。')
    differences = {k: {left_label: left.get(k), right_label: right.get(k)}
                   for k in sorted(set(left) | set(right)) if left.get(k) != right.get(k)}
    detail = json.dumps(differences, ensure_ascii=False, sort_keys=True)
    try:
        require(compatible_software(left) == compatible_software(right), '照合対象の環境項目が異なります。')
    except ValueError as exc:
        raise ValueError(f'{left_label} / {right_label}: {exc}\n環境差分: {detail}') from exc
    result = {'status': 'passed', 'policy': RUNTIME_COMPATIBILITY_POLICY,
              'left_role': left_label, 'right_role': right_label,
              'left_software': copy.deepcopy(left), 'right_software': copy.deepcopy(right),
              'accepted_differences': differences,
              'same_worker_resume_policy': 'exact_identity_unchanged'}
    print(f'担当間の環境照合: {left_label} / {right_label} 合格。許容差: {detail}', flush=True)
    return result


def _config(config, synthetic=False):
    from gima3d_next.train import _configuration
    cfg = _configuration(config)
    require(config.get('targets') == ALL_TARGETS, '5物性の順序・一覧が論文設定と一致しません。')
    require(set(cfg['models']) == MODEL_FAMILIES and len(cfg['models']) == 3, '3学習器の設定が異なります。')
    require(synthetic or cfg['seeds'] == [11, 22, 33, 42, 55], '論文設定の5 seedが必要です。')
    require(cfg['ablation_family'] == 'residual_block', '群除去の学習器が論文設定と異なります。')
    require(config.get('stress', {}).get('enabled', True) is True and
            config.get('stress', {}).get('prediction_responses', False) is False,
            '独立stress実行には学習器非依存のstress設定が必要です。')
    return cfg


def _target_receipt(receipt, target):
    value = copy.deepcopy(receipt); j = receipt['target_names'].index(target)
    for key in ('target_names', 'target_units', 'y_mean', 'y_scale'):
        value[key] = [receipt[key][j]]
    value['learning_scope'] = 'independent_single_target'
    return value


def _predictions(path, target, unit, seeds, synthetic):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        require(data['target_names'].tolist() == [target] and data['target_units'].tolist() == [unit],
                '保存予測の物性・単位が不一致です: ' + str(path))
        split_ids = {}
        for split in ('valid', 'test'):
            ids = np.asarray(data[split + '_gdb_ids'])
            require(ids.ndim == 1 and len(ids) > 0 and len(np.unique(ids)) == len(ids), '予測の分子IDが不正です。')
            require(synthetic or len(ids) == 1000, '予測の分割サイズが1000ではありません。')
            for suffix in ('prediction', 'target'):
                array = data[split + '_' + suffix]
                require(array.shape == (len(ids), 1) and np.isfinite(array).all(), '保存予測の形状・有限性が不正です。')
            split_ids[split] = ids.tolist()
        require(not set(split_ids['valid']) & set(split_ids['test']), '検証集合とテスト集合が重複しています。')
        seed_pred = data['seed_test_predictions']
        require(seed_pred.shape == (len(seeds), len(split_ids['test']), 1) and np.isfinite(seed_pred).all(),
                'seed別保存予測が不足または不正です。')
        require(np.allclose(seed_pred.mean(axis=0), data['test_prediction'], rtol=1e-6, atol=1e-7),
                'アンサンブル予測とseed平均が一致しません。')
        if not synthetic:
            from gima3d_fixed.dataset_policy import make_dataset_spec
            expected = make_dataset_spec()['splits_by_gdb_id']
            require(all(split_ids[s] == expected[s] for s in ('valid', 'test')), '固定分割の分子IDが一致しません。')
        return split_ids


def _completed(directory, expected_hash, family, seed, cfg, n_columns, verify_weights):
    record = read_json(directory / 'completed.json'); ident = record.get('identity', {})
    require(record.get('status') == 'passed' and record.get('identity_sha256') == digest(ident),
            'モデルの完了記録が不正です: ' + str(directory))
    require(ident.get('experiment_hash') == expected_hash and ident.get('family') == family and
            ident.get('seed') == seed and ident.get('configuration') == cfg, 'モデル条件が不一致です。')
    columns = ident.get('column_indices', [])
    require(len(columns) == n_columns and columns == sorted(set(columns)) and all(isinstance(x, int) and x >= 0 for x in columns),
            'モデルの入力列が不正です。')
    artifacts = record.get('artifact_sha256', {})
    require(record.get('model_file') in artifacts and 'valid_prediction.npz' in artifacts,
            'モデル・検証予測のハッシュ記録がありません。')
    out = []
    for name, expected in artifacts.items():
        path = under(directory, name)
        require(path.is_file(), '完了モデルのファイルがありません: ' + str(path))
        if verify_weights:
            require(sha_file(path) == expected, 'モデルまたは保存予測のハッシュが不一致です: ' + str(path))
        stat = path.stat()
        out.append({'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                    'sha256': expected})
    return out


def _validate_target(run_dir, target, receipt, cfg, verify_weights, run_identity=None):
    base = run_dir / 'targets' / target; training = base / 'training'; ablation = base / 'ablation'
    summary = read_json(training / 'summary.json'); ident = read_json(training / 'identity.json')
    selection = read_json(training / 'selection.json'); expected = digest(ident)
    require(summary.get('status') == 'passed' and summary.get('experiment_hash') == expected and
            selection.get('experiment_hash') == expected, '物性学習が完了していません: ' + target)
    require(summary.get('configuration') == cfg and ident.get('configuration') == cfg and
            summary.get('input_manifest') == _target_receipt(receipt, target) and
            ident.get('input') == summary['input_manifest'], '物性学習の入力・条件が一致しません: ' + target)
    require(summary.get('test_used_for_selection') is False and selection.get('test_used_for_selection') is False and
            selection.get('selected_family') == summary.get('selected_family'), '検証集合だけによるモデル選択の記録が不一致です。')
    require(summary.get('n_features') == receipt['n_features'] and summary.get('n_targets') == 1, '学習の特徴数・出力数が不一致です。')
    require(ident.get('target_names') == [target] and ident.get('target_units') == summary['input_manifest']['target_units'] and
            ident.get('runtime') == summary.get('runtime') and ident.get('test_used_for_selection') is False,
            '物性・単位・学習環境の記録が一致しません。')
    if run_identity is not None:
        require(ident.get('sources') == {name: run_identity['source_hashes']['gima3d_next/' + name]
                                       for name in ('train.py', 'models.py')}, '学習実装のハッシュが一致しません。')
    models = summary.get('models', [])
    require(len(models) == len(cfg['models']) and {m['family'] for m in models} == set(cfg['models']), '比較モデルが不足・重複しています。')
    artifacts = []; reference_ids = None; unit = receipt['target_units'][receipt['target_names'].index(target)]
    for row in models:
        require(row.get('seeds') == cfg['seeds'] and row.get('n_seeds') == len(cfg['seeds']), '予測のseedが不足しています。')
        ids = _predictions(under(training, row['predictions_file']), target, unit, cfg['seeds'], receipt.get('synthetic', False))
        require(reference_ids is None or reference_ids == ids, 'モデル間で評価分子が異なります。'); reference_ids = ids
        for seed in cfg['seeds']:
            artifacts += _completed(training / row['family'] / f'seed_{seed}', expected, row['family'], seed,
                                    cfg, receipt['n_features'], verify_weights)
    abl = read_json(ablation / 'summary.json'); aid = read_json(ablation / 'identity.json')
    groups = receipt['group_counts']; rows = abl.get('ablations', [])
    require(abl.get('status') == 'passed' and abl.get('identity_sha256') == digest(aid) and
            aid.get('training_experiment_hash') == expected and aid.get('configuration') == cfg and
            aid.get('family') == cfg['ablation_family'], '群除去の条件・完了記録が不一致です。')
    require(len(rows) == 9 and {r['removed_group'] for r in rows} == set(groups) and
            set(aid.get('groups', [])) == set(groups) and len(aid.get('groups', [])) == 9,
            '9群の群除去結果が不足・重複しています。')
    full = next(row for row in models if row['family'] == cfg['ablation_family'])
    require(abl.get('full_model_metrics') == full and abl.get('no_refit_of_descriptor_basis_columns_or_scaler') is True,
            '群除去と全特徴モデルの対応が不一致です。')
    for row in rows:
        group = row['removed_group']; n_columns = receipt['n_features'] - groups[group]
        require(row.get('family') == cfg['ablation_family'] and row.get('seeds') == cfg['seeds'] and
                row.get('n_removed') == groups[group] and row.get('n_features') == n_columns,
                '群除去のseed・列数が不一致です。')
        folder = ablation / ('drop_' + group)
        require(_predictions(folder / 'predictions.npz', target, unit, cfg['seeds'], receipt.get('synthetic', False)) == reference_ids,
                '群除去と全特徴で評価分子が異なります。')
        for seed in cfg['seeds']:
            artifacts += _completed(folder / f'seed_{seed}', digest(aid), cfg['ablation_family'], seed, cfg, n_columns, verify_weights)
    return artifacts, reference_ids


def _validate_stress(run_dir, receipt, config):
    from gima3d_next.stress import _settings
    summary = read_json(run_dir / 'stress/stress_summary.json')
    cfg = _settings(config, max(8000, config.get('stress', {}).get('n_background', 0)))
    require(summary.get('status') == 'passed' and summary.get('completed_stages') == ['local', 'torsion', 'mirror'] and
            summary.get('stress_config') == cfg and summary.get('prediction_responses') is False,
            'stressの全段階が完了していないか、条件が不一致です。')
    require(summary.get('source_schema_hash') == receipt['source']['schema_hash'], 'stressの記述子列定義が一致しません。')
    cohorts = summary.get('cohorts', {})
    require(all(len(cohorts.get(k, [])) == cfg['n_' + k] and len(set(cohorts[k])) == cfg['n_' + k]
                for k in ('local', 'torsion', 'mirror')), 'stressの分子集合が不足しています。')
    n = sum(len(cohorts[k]) for k in ('local', 'torsion', 'mirror'))
    require(summary.get('n_expected') == n == summary.get('n_validated'), 'stressの検証件数が一致しません。')
    response = run_dir / 'stress/responses' / summary['analysis_hash'][:20]
    aid = read_json(response / 'identity.json')
    require(digest(aid) == summary['analysis_hash'] and aid.get('feature_context_sha256') == summary['feature_context_sha256'] and
            aid.get('predictor_identity') is None and aid.get('target_names') == receipt['target_names'] and
            aid.get('target_units') == receipt['target_units'], 'stress応答の識別情報が不一致です。')
    require(read_json(response / 'stress_summary.json') == summary, 'stressの二つの完了記録が一致しません。')
    for name in ('cohort_selection.json', 'descriptor_response_summary.json', 'eligible_ids_by_kind.json',
                 'table2_figure2_nine_group_responses.json'):
        require((response / name).is_file(), 'stress集計ファイルが不足しています: ' + name)
    require(read_json(response / 'cohort_selection.json').get('cohorts') == cohorts, 'stressの選択分子の記録が一致しません。')
    require(bool(read_json(response / 'descriptor_response_summary.json')), 'stress応答の集計が空です。')
    paper = read_json(response / 'table2_figure2_nine_group_responses.json')
    require(len(paper) == 10 and {r['group'].lower() for r in paper} ==
            {g.lower() for g in receipt['group_counts']} | {'all'}, 'Table 2 / Figure 2の9群と全列の集計が不足しています。')
    return response


def _light_files(run_dir, role):
    for path in sorted(run_dir.rglob('*')):
        if not path.is_file() or '.partial' in path.name:
            continue
        rel = path.relative_to(run_dir)
        if any(p in rel.parts for p in ('feature_cache', 'checkpoints', 'report')) or path.name == 'return_inventory.json':
            continue
        if rel.parts[0] == 'targets' and (len(rel.parts) < 2 or rel.parts[1] not in ROLE_TARGETS[role]):
            continue
        if rel.parts[0] == 'stress' and role != 'stress':
            continue
        if path.suffix in LIGHT_SUFFIXES or path.name == 'predictions.npz':
            yield path


def seal_worker(role, run_dir, parallel_root, config):
    """Validate a stable completed worker and publish a hash-bound completion marker."""
    require(role in ROLE_TARGETS, '未知のworker役割です。')
    run_dir = Path(run_dir).resolve(); root = Path(parallel_root).resolve()
    identity = read_json(run_dir / 'run_identity.json'); receipt = read_json(run_dir / 'input_receipt.json')
    cfg = _config(config, bool(receipt.get('synthetic', False)))
    require(identity.get('config') == config and read_json(run_dir / 'paper_config.json') == config, '実行設定が一致しません。')
    require(receipt.get('target_names') == ALL_TARGETS and len(receipt.get('group_counts', {})) == 9 and
            sum(receipt['group_counts'].values()) == receipt['n_features'], '共通入力の物性・9群の列定義が不一致です。')
    require(receipt.get('synthetic', False) or (receipt.get('n_molecules') == 10000 and receipt.get('n_features') == 2756),
            '固定10000分子・2756列の入力ではありません。')
    require(identity.get('source_results') == receipt.get('source') and identity.get('targets_sha256') == receipt.get('targets_sha256'),
            '実行定義と入力の識別情報が一致しません。')
    if not receipt.get('synthetic', False):
        for name, expected in identity['source_hashes'].items():
            source = under(run_dir / 'source', name)
            require(source.is_file() and sha_file(source) == expected, '科学計算ソースの保存記録が一致しません: ' + name)
    require(read_json(run_dir / 'stages/preflight.json').get('status') == 'passed', '短い修正検証が完了していません。')
    observed = {p.name for p in (run_dir / 'targets').iterdir() if p.is_dir()} if (run_dir / 'targets').exists() else set()
    require(observed == set(ROLE_TARGETS[role]), 'workerに割り当てた物性と実際の物性フォルダが一致しません: ' + role)
    artifacts = []; ids = None
    if role == 'stress':
        require(read_json(run_dir / 'stages/stress.json').get('status') == 'passed', 'stress実行段階が未完了です。')
        _validate_stress(run_dir, receipt, config)
    else:
        for target in ROLE_TARGETS[role]:
            items, current_ids = _validate_target(run_dir, target, receipt, cfg, True, identity)
            require(ids is None or ids == current_ids, '物性間で評価分子が異なります。'); ids = current_ids; artifacts += items
    files = []
    for path in _light_files(run_dir, role):
        stat = path.stat(); value = sha_file(path)
        require(path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns,
                '確認中に結果ファイルが更新されました。元の処理の停止後に再実行してください。')
        files.append({'path': str(path.relative_to(run_dir)), 'size': stat.st_size, 'sha256': value})
    result = {'version': VERSION, 'status': 'passed', 'role': role, 'targets': ROLE_TARGETS[role],
              'run_dir': str(run_dir), 'run_identity': identity, 'input_receipt': receipt,
              'configuration_sha256': digest(config), 'scientific_identity_sha256': digest(scientific_identity(identity)),
              'runtime': identity.get('software'), 'inventory': files, 'model_artifacts': artifacts,
              'model_weights_verified_at_seal': True, 'split_ids': ids,
              'completed_unix': time.time(), 'synthetic': bool(receipt.get('synthetic', False))}
    result['seal_sha256'] = digest(result)
    verify_worker(result, config, verify_weights=False)
    dest = root / role / 'parallel_completed.json'
    if dest.exists():
        old = read_json(dest)
        require(old['run_dir'] == result['run_dir'] and old['run_identity'] == result['run_identity'], '別の完了結果で上書きできません。')
        return verify_worker(old, config)
    write_json(dest, result)
    print('worker完了・整合性確認済み:', role, str(dest), flush=True)
    return result


def verify_worker(marker, config, verify_weights=False):
    """Hash-check report inputs; model bytes verified at sealing, stats on fast reuse."""
    if isinstance(marker, (str, Path)):
        marker = read_json(marker)
    value = dict(marker); seal = value.pop('seal_sha256', None)
    require(seal == digest(value) and marker.get('status') == 'passed' and marker.get('version') == VERSION,
            'worker完了記録が不正・変更済みです。')
    role = marker['role']; require(role in ROLE_TARGETS and marker['targets'] == ROLE_TARGETS[role], 'workerの役割が一致しません。')
    require(marker['configuration_sha256'] == digest(config) and marker['run_identity']['config'] == config,
            '完了結果の計算条件が一致しません。')
    run_dir = Path(marker['run_dir'])
    for row in marker['inventory']:
        path = under(run_dir, row['path'])
        require(path.is_file() and path.stat().st_size == row['size'] and sha_file(path) == row['sha256'],
                '完了後のファイル欠落・変更を検出しました: ' + str(path))
    for row in marker['model_artifacts']:
        path = Path(row['path'])
        require(path.resolve().is_relative_to(run_dir.resolve()) and path.is_file(), '完了モデルがありません: ' + str(path))
        stat = path.stat()
        require(stat.st_size == row['size'], '完了モデルのサイズが変化しました: ' + str(path))
        if verify_weights or stat.st_mtime_ns != row['mtime_ns']:
            require(sha_file(path) == row['sha256'], '完了モデルのハッシュが一致しません: ' + str(path))
    return marker


def run_worker(role, input_dir, parallel_root, local_root, config, recover_lock_token=None, preflight_only=False):
    from gima3d_next.core import run_identity
    from gima3d_next.run import execute
    _config(config); require(role in ROLE_TARGETS, '未知のworker役割です。')
    root = Path(parallel_root).resolve(); role_root = root / role
    current = run_identity(config); run_dir = role_root / digest(current)[:20]
    binding = {'version': VERSION, 'role': role, 'targets': ROLE_TARGETS[role], 'run_identity': current,
               'input_dir': str(Path(input_dir).resolve()), 'run_dir': str(run_dir)}
    with role_lock(role_root, recover_lock_token):
        for other in ROLE_TARGETS:
            sibling_path = root / other / 'parallel_started.json'
            if other != role and sibling_path.is_file():
                sibling = read_json(sibling_path)['run_identity']
                require(scientific_identity(sibling) == scientific_identity(current),
                        '開始済みの他workerと入力定義・設定・実装が異なります: ' + other)
                check_software_pair(sibling['software'], current['software'], other, role)
        start = role_root / 'parallel_started.json'
        if start.exists():
            require(read_json(start) == binding, '再開時のPython・ライブラリ・GPU・入力・設定が前回と異なります。'
                    '別結果として再計算する前に環境設定を揃えてください。既存結果には上書きしていません。')
        else:
            require(not list(role_root.glob('*/run_identity.json')), '完了登録されていない既存結果があります。新しい並列保存先を指定してください。')
            write_json(start, binding)
        completed = role_root / 'parallel_completed.json'
        if completed.exists():
            sealed = verify_worker(completed, config)
            require(sealed['run_identity'] == current and Path(sealed['run_dir']).resolve() == run_dir.resolve(),
                    '完了結果と再開するworkerの実行定義が一致しません。')
            print('完了済みのworkerを確認しました。再学習は行いません:', role, flush=True)
            return run_dir
        local = Path(local_root) / role
        preflight = run_dir / 'stages/preflight.json'
        if preflight_only or not preflight.is_file() or read_json(preflight).get('status') != 'passed':
            execute('preflight', input_dir, role_root, local, config)
        if preflight_only:
            print('短い修正検証が完了しました。長時間計算セルへ進めます:', role, flush=True)
            return run_dir
        if role == 'stress':
            execute('stress', input_dir, role_root, local, config)
        else:
            for target in ROLE_TARGETS[role]:
                execute('prediction', input_dir, role_root, local, config, [target])
                execute('ablation', input_dir, role_root, local, config, [target])
        source_copy = run_dir / 'source/gima3d_parallel.py'
        source_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__), source_copy)
        seal_worker(role, run_dir, root, config)
        return run_dir


def _copy_one(source_root, row, destination_root):
    source = under(source_root, row['path']); dest = under(destination_root, row['path'])
    require(sha_file(source) == row['sha256'], 'コピー前に元ファイルが変更されました。')
    dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, dest)
    require(sha_file(dest) == row['sha256'] and sha_file(source) == row['sha256'], '結果コピーのハッシュ確認に失敗しました。')


def merge(parallel_root, config, recover_lock_token=None):
    """Merge only sealed immutable report inputs; source model files stay in workers."""
    from gima3d_next.report import run_report
    from gima3d_next.run import make_return_zip
    from gima3d_next.core import run_identity
    root = Path(parallel_root).resolve()
    with role_lock(root / 'merge', recover_lock_token):
        missing = [r for r in ROLE_TARGETS if not (root / r / 'parallel_completed.json').is_file()]
        require(not missing, '未完了のworkerがあります。完了後に集計セルだけ再実行してください: ' + ', '.join(missing))
        workers = {r: verify_worker(root / r / 'parallel_completed.json', config) for r in ROLE_TARGETS}
        require(all(worker['role'] == role for role, worker in workers.items()), 'worker完了記録が別の役割の保存先に置かれています。')
        reference = workers['train_A']
        _config(config, bool(reference['input_receipt'].get('synthetic', False)))
        require(run_identity(config)['source_hashes'] == reference['run_identity']['source_hashes'],
                '集計用の科学計算ソースがworkerの実装と異なります。配布Notebookのコードを揃えてください。')
        environment_checks = {}
        for role, worker in workers.items():
            require(scientific_identity(worker['run_identity']) == scientific_identity(reference['run_identity']) and
                    scientific_receipt(worker['input_receipt']) == scientific_receipt(reference['input_receipt']),
                    'worker間で入力・変換・設定・実装が一致しません: ' + role)
            environment_checks[role] = check_software_pair(worker['runtime'], reference['runtime'], role, 'reference_train_A')
        require(workers['train_A']['split_ids'] == workers['train_B']['split_ids'], 'GPU worker間で評価分子が異なります。')
        contract = {'version': VERSION, 'scientific_identity': scientific_identity(reference['run_identity']),
                    'workers': {role: worker['seal_sha256'] for role, worker in workers.items()},
                    'runtime_comparison_policy': RUNTIME_COMPATIBILITY_POLICY}
        merged_hash = digest(contract); dest = root / 'merged' / merged_hash[:20]
        marker_path = dest / 'parallel_merged_completed.json'
        if marker_path.exists():
            saved = read_json(marker_path)
            require(saved.get('contract') == contract, '集計済み結果の条件が一致しません。')
            for row in saved['inventory']:
                path = under(dest, row['path'])
                require(path.is_file() and sha_file(path) == row['sha256'], '集計済みファイルの変更を検出しました。')
            write_json(root / 'parallel_merge.json', {'status': 'passed', 'run_dir': str(dest), 'merged_sha256': merged_hash,
                                                     'synthetic': saved['synthetic']})
            return dest
        # Unique incomplete directories are resumable; no worker folder is modified.
        dest.mkdir(parents=True, exist_ok=True)
        for role, worker in workers.items():
            provenance = dest / 'workers' / role
            provenance.mkdir(parents=True, exist_ok=True)
            write_json(provenance / 'parallel_completed.json', worker)
            for row in worker['inventory']:
                rel = Path(row['path'])
                if rel.parts[0] in ('targets', 'stress') or (role == 'train_A' and rel.parts[0] == 'source'):
                    _copy_one(worker['run_dir'], row, dest)
                elif rel.name in ('run_identity.json', 'input_receipt.json', 'paper_config.json') or rel.parts[0] == 'stages':
                    _copy_one(worker['run_dir'], row, provenance)
        summary_path = dest / 'stress/stress_summary.json'; stress = read_json(summary_path)
        original_result_dir = stress.get('result_dir'); response = dest / 'stress/responses' / stress['analysis_hash'][:20]
        stress['result_dir'] = str(response.resolve())
        write_json(summary_path, stress); write_json(response / 'stress_summary.json', stress)
        write_json(dest / 'stress/latest.json', {'result_dir': str(response.resolve()), 'analysis_hash': stress['analysis_hash'],
                                               'feature_context_sha256': stress['feature_context_sha256']})
        write_json(dest / 'paper_config.json', config); write_json(dest / 'input_receipt.json', reference['input_receipt'])
        provenance = {'version': VERSION, 'kind': 'parallel_aggregate', 'scientific_identity': contract['scientific_identity'],
                      'worker_run_identities': {r: w['run_identity'] for r, w in workers.items()},
                      'worker_run_directories': {r: w['run_dir'] for r, w in workers.items()},
                      'worker_seals': contract['workers'], 'original_stress_result_dir': original_result_dir,
                      'model_weights': 'Verified on worker sealing; retained in the original worker folders.',
                      'runtime_policy': RUNTIME_COMPATIBILITY_POLICY,
                      'runtime_checks': environment_checks}
        write_json(dest / 'run_identity.json', provenance)
        report = run_report(dest, config)
        require(report.get('status') == 'passed' and report.get('all_reported_stages_passed') is True and
                len(report.get('stages', [])) == 11 and all(s['status'] == 'passed' for s in report['stages']),
                '5物性の予測・群除去とstressの計11段階が揃っていません。論文用の完了結果として確定しません。')
        make_return_zip(dest)
        inventory = [{'path': str(p.relative_to(dest)), 'size': p.stat().st_size, 'sha256': sha_file(p)}
                     for p in sorted(dest.rglob('*')) if p.is_file() and '.partial' not in p.name and p != marker_path]
        result = {'version': VERSION, 'status': 'passed', 'contract': contract, 'inventory': inventory,
                  'all_11_stages_passed': True, 'synthetic': report.get('contains_synthetic_test_data', False)}
        write_json(marker_path, result)
        write_json(root / 'parallel_merge.json', {'status': 'passed', 'run_dir': str(dest), 'merged_sha256': merged_hash,
                                                'synthetic': result['synthetic']})
        print('全11段階の集計が完了しました:', dest, flush=True)
        return dest


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt('停止要求を受け取りました。完了済みの結果を保護して終了します。')
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description='GIMA-3D fixed-protocol parallel workers and validated merge')
    parser.add_argument('--role', required=True, choices=[*ROLE_TARGETS, 'merge'])
    for flag in ('input-dir', 'parallel-root', 'local-root', 'config'):
        parser.add_argument('--' + flag, required=True)
    parser.add_argument('--recover-lock-token', default=None)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(); config = read_json(args.config)
    # Must be applied before importing matplotlib in a dedicated Python child.
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('MPLCONFIGDIR', str(Path(args.local_root) / 'matplotlib'))
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    if args.role == 'merge':
        require(not args.preflight_only, '集計には --preflight-only を指定できません。')
        merge(args.parallel_root, config, args.recover_lock_token)
    else:
        run_worker(args.role, args.input_dir, args.parallel_root, args.local_root, config,
                   args.recover_lock_token, args.preflight_only)


if __name__ == '__main__':
    main()
