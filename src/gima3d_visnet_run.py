"""確定したGIMA入力に対応するViSNet参照計算と比較集計。

既存のGIMA学習・stress・集計フォルダは変更せず、ViSNetは独立した担当で
実行する。同じ担当を複数のランタイムで同時起動しないこと。
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import time

import gima3d_parallel as parallel

VERSION = 'GIMA3D_VisNet_reference_parallel_v1.0.0'
TARGETS = ['mu', 'alpha', 'gap', 'U0', 'Cv']
READABLE_SUFFIXES = {'.json', '.csv', '.html', '.png', '.svg', '.md', '.py', '.txt'}

read_json = parallel.read_json
write_json = parallel.write_json
sha_file = parallel.sha_file
digest = parallel.digest
require = parallel.require
under = parallel.under


def _module_hashes():
    import gima3d_visnet
    return {
        'gima3d_visnet.py': sha_file(Path(gima3d_visnet.__file__)),
        'gima3d_visnet_run.py': sha_file(Path(__file__)),
        'gima3d_parallel.py': sha_file(Path(parallel.__file__)),
    }


def make_identity(paper_config, visnet_config):
    from gima3d_next.core import run_identity
    gima_identity = run_identity(paper_config)
    return {
        'version': VERSION,
        'kind': 'independent_single_target_VisNet_reference',
        'gima_contract': gima_identity,
        'visnet_config': copy.deepcopy(visnet_config),
        'source_hashes': _module_hashes(),
        'software': {**gima_identity['software'],
                     'torch_geometric': importlib.metadata.version('torch-geometric')},
        'target_names': TARGETS,
        'reference_seed': 42,
        'comparison_role': 'single_seed_reference; not_a_five_seed_benchmark',
        'input_representation': 'atomic_numbers_and_saved_QM9_DFT_coordinates; no_GIMA_columns',
    }


def _check_paper_config(paper_config):
    from gima3d_visnet import DEFAULT_CONFIG
    parallel._config(paper_config)
    require(paper_config.get('targets') == TARGETS, '共通5物性の設定が一致しません。')
    return copy.deepcopy(DEFAULT_CONFIG)


def _check_siblings(root, gima_identity):
    """先に開始したGIMA担当の実行記録だけを照合。stress計算はしない。"""
    checks = {}
    for role in parallel.ROLE_TARGETS:
        path = root / role / 'parallel_started.json'
        if path.is_file():
            other = read_json(path)['run_identity']
            require(parallel.scientific_identity(other) == parallel.scientific_identity(gima_identity),
                    'GIMA担当と入力定義・実装・設定が異なります: ' + role)
            checks[role] = parallel.check_software_pair(other['software'], gima_identity['software'], role, 'visnet')
    # 他担当が未開始でも、現在の環境が配布版の固定条件を満たすことを確認する。
    parallel.compatible_software(gima_identity['software'])
    return {'policy': parallel.RUNTIME_COMPATIBILITY_POLICY, 'checks': checks,
            'stress_computation_performed': False}


def _files(run_dir, include_weights=True):
    for path in sorted(Path(run_dir).rglob('*')):
        if not path.is_file() or '.partial' in path.name or path.name == 'last_epoch.pt':
            continue
        rel = path.relative_to(run_dir)
        if any(part in rel.parts for part in ('report', 'checkpoints')) or path.name in {'visnet_completed.json', 'resume.json'}:
            continue
        if path.suffix in READABLE_SUFFIXES or path.name == 'predictions.npz' or (
                include_weights and path.name == 'model.pt'):
            yield path


def _inventory(run_dir):
    items = []
    for path in _files(run_dir):
        before = path.stat()
        value = sha_file(path)
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                '確認中にViSNet結果が変更されました: ' + str(path))
        items.append({'path': str(path.relative_to(run_dir)), 'size': before.st_size, 'sha256': value})
    return items


def _check_saved_targets(run_dir, receipt, visnet_config):
    import gima3d_visnet
    geometry = read_json(run_dir / 'geometry_manifest.json')
    geometry_body = dict(geometry); geometry_hash = geometry_body.pop('sha256', None)
    require(geometry_hash == digest(geometry_body), '共通QM9座標の識別情報が不正です。')
    actual = {p.name for p in (run_dir / 'targets').iterdir() if p.is_dir()}
    require(actual == set(TARGETS), 'ViSNetの5物性が不足または重複しています。')
    all_ids = None
    for target in TARGETS:
        target_receipt = parallel._target_receipt(receipt, target)
        summary = gima3d_visnet.validate_saved_target(
            run_dir / 'targets' / target, expected_receipt=receipt,
            expected_cfg=visnet_config)
        target_identity = read_json(run_dir / 'targets' / target / 'training/identity.json')
        require(summary.get('geometry_manifest_sha256') == geometry_hash and
                target_identity.get('geometry_manifest_sha256') == geometry_hash,
                'ViSNetの物性間で使用したQM9座標が一致しません: ' + target)
        require(summary.get('status') == 'passed' and summary.get('test_used_for_selection') is False,
                'ViSNetの学習完了・検証集合による選択を確認できません: ' + target)
        rows = summary.get('models', [])
        require(len(rows) == 1 and rows[0].get('family') == 'ViSNet' and
                rows[0].get('seeds') == [42] and rows[0].get('n_seeds') == 1,
                'ViSNetは各物性seed 42の1回を参照値として使用します。')
        require(summary.get('input_manifest') == target_receipt and summary.get('n_targets') == 1,
                'ViSNetの物性・入力・変換の記録が一致しません。')
        path = under(run_dir / 'targets' / target / 'training', rows[0]['predictions_file'])
        unit = receipt['target_units'][receipt['target_names'].index(target)]
        ids = parallel._predictions(path, target, unit, [42], bool(receipt.get('synthetic', False)))
        require(all_ids is None or ids == all_ids, 'ViSNetの物性間で評価分子が異なります。')
        all_ids = ids
    return all_ids


def seal_visnet(run_dir, parallel_root, paper_config, visnet_config):
    """全5学習の正常完了・モデル・予測値を確認して完了を確定する。"""
    run_dir = Path(run_dir).resolve(); root = Path(parallel_root).resolve()
    identity = read_json(run_dir / 'run_identity.json')
    receipt = read_json(run_dir / 'input_receipt.json')
    geometry = read_json(run_dir / 'geometry_manifest.json')
    require(identity.get('version') == VERSION and identity.get('target_names') == TARGETS and
            identity.get('reference_seed') == 42 and identity.get('visnet_config') == visnet_config,
            'ViSNet実行条件が一致しません。')
    require(identity['gima_contract']['config'] == paper_config and
            read_json(run_dir / 'paper_config.json') == paper_config and
            read_json(run_dir / 'visnet_config.json') == visnet_config,
            '共通設定またはViSNet設定が一致しません。')
    require(receipt.get('target_names') == TARGETS and
            identity['gima_contract']['source_results'] == receipt.get('source') and
            identity['gima_contract']['targets_sha256'] == receipt.get('targets_sha256'),
            '共通入力とViSNetの入力識別情報が一致しません。')
    require(receipt.get('synthetic', False) or
            (receipt.get('n_molecules') == 10000 and receipt.get('n_features') == 2756),
            '今回確定した10000分子・2756列の共通入力ではありません。')
    require(read_json(run_dir / 'stages/preflight.json').get('status') == 'passed' and
            read_json(run_dir / 'stages/train.json').get('status') == 'passed',
            'ViSNetの入力照合または学習段階が未完了です。')
    ids = _check_saved_targets(run_dir, receipt, visnet_config)
    marker = {'version': VERSION, 'role': 'visnet', 'status': 'passed',
        'run_dir': str(run_dir), 'run_identity': identity, 'input_receipt': receipt,
        'geometry_manifest': geometry, 'geometry_manifest_sha256': digest(geometry),
        'split_ids': ids, 'targets': TARGETS, 'seeds': [42],
        'paper_config_sha256': digest(paper_config), 'inventory': _inventory(run_dir),
        'completed_unix': time.time(), 'synthetic': bool(receipt.get('synthetic', False))}
    marker['seal_sha256'] = digest(marker)
    verify_visnet(marker, paper_config, visnet_config)
    destination = root / 'visnet/visnet_completed.json'
    if destination.exists():
        old = verify_visnet(destination, paper_config, visnet_config)
        require(old['run_identity'] == identity and old['run_dir'] == str(run_dir),
                '別のViSNet完了結果への上書きはできません。')
        return old
    write_json(destination, marker)
    print('ViSNet 5物性の完了を確認しました:', destination, flush=True)
    return marker


def verify_visnet(marker, paper_config, visnet_config=None):
    if isinstance(marker, (str, Path)):
        marker = read_json(marker)
    value = dict(marker); seal = value.pop('seal_sha256', None)
    require(seal == digest(value) and marker.get('version') == VERSION and
            marker.get('status') == 'passed' and marker.get('role') == 'visnet',
            'ViSNetの完了記録が不正または変更されています。')
    require(marker.get('targets') == TARGETS and marker.get('seeds') == [42] and
            marker['paper_config_sha256'] == digest(paper_config), 'VisNetの物性・seed・共通設定が異なります。')
    identity = marker['run_identity']; run_dir = Path(marker['run_dir']).resolve()
    require(identity['gima_contract']['config'] == paper_config and
            (visnet_config is None or identity['visnet_config'] == visnet_config), 'VisNetの学習条件が異なります。')
    require(marker['geometry_manifest_sha256'] == digest(marker['geometry_manifest']),
            'ViSNetのQM9座標記録が一致しません。')
    paths = [row['path'] for row in marker['inventory']]
    require(len(paths) == len(set(paths)), 'ViSNetの保存ファイル一覧が重複しています。')
    for row in marker['inventory']:
        path = under(run_dir, row['path'])
        require(path.is_file() and path.stat().st_size == row['size'] and sha_file(path) == row['sha256'],
                'ViSNetの完了ファイルが欠落・破損・変更しています: ' + str(path))
    require(read_json(run_dir / 'run_identity.json') == identity and
            read_json(run_dir / 'input_receipt.json') == marker['input_receipt'] and
            read_json(run_dir / 'geometry_manifest.json') == marker['geometry_manifest'],
            'ViSNetの完了記録と保存された実行定義が異なります。')
    return marker


def run_worker(stage, input_dir, parallel_root, local_root, paper_config, recover_lock_token=None):
    import gima3d_visnet
    from gima3d_next.core import load_context
    require(stage in ('preflight', 'train'), 'ViSNet実行段階が不正です。')
    cfg = _check_paper_config(paper_config)
    root = Path(parallel_root).resolve(); role_root = root / 'visnet'
    identity = make_identity(paper_config, cfg)
    run_dir = role_root / digest(identity)[:20]
    binding = {'version': VERSION, 'role': 'visnet', 'run_identity': identity,
               'input_dir': str(Path(input_dir).resolve()), 'run_dir': str(run_dir)}
    with parallel.role_lock(role_root, recover_lock_token):
        environment_checks = _check_siblings(root, identity['gima_contract'])
        started = role_root / 'visnet_started.json'
        if started.exists():
            require(read_json(started) == binding,
                    'ViSNetの再開条件・入力・Python/ライブラリ/GPUが前回と異なります。既存結果へ上書きしません。')
        else:
            require(not list(role_root.glob('*/run_identity.json')),
                    '開始記録のない既存ViSNet結果があります。保存先を確認してください。')
        completed = role_root / 'visnet_completed.json'
        if completed.exists():
            marker = verify_visnet(completed, paper_config, cfg)
            require(Path(marker['run_dir']).resolve() == run_dir and marker['run_identity'] == identity,
                    '保存先に別のViSNet完了記録があります。')
            print('ViSNetは5物性とも完了済みです。再学習しません:', run_dir, flush=True)
            return run_dir
        ctx = load_context(input_dir, Path(local_root) / 'common_input', paper_config)
        graph_context = gima3d_visnet.load_graph_context(ctx)
        # 初回の入力パス誤りで開始条件を固定しない。検証済み入力を取得後に確定。
        if not started.exists():
            write_json(started, binding)
        run_dir.mkdir(parents=True, exist_ok=True)
        # 担当が後から増えても科学的identityや学習再開条件は変えず、照合履歴を別保存する。
        write_json(run_dir / 'environment_checks' / (digest(environment_checks)[:20] + '.json'), environment_checks)
        for name, content in [('run_identity.json', identity), ('input_receipt.json', ctx['manifest']),
                              ('geometry_manifest.json', graph_context['geometry_manifest']),
                              ('paper_config.json', paper_config), ('visnet_config.json', cfg)]:
            path = run_dir / name
            require(not path.exists() or read_json(path) == content, '保存済みの入力・座標・設定と一致しません: ' + name)
            write_json(path, content)
        preflight = run_dir / 'stages/preflight.json'
        if stage == 'preflight' or not preflight.is_file() or read_json(preflight).get('status') != 'passed':
            write_json(preflight, {'status': 'running', 'stage': 'preflight'})
            try:
                result = gima3d_visnet.preflight(ctx, graph_context, cfg, run_dir)
                require(result.get('status') == 'passed', 'ViSNetの短い動作確認が合格していません。')
                write_json(preflight, {'status': 'passed', 'stage': 'preflight', 'result': result})
            except BaseException as exc:
                write_json(preflight, {'status': 'failed', 'reason': type(exc).__name__ + ': ' + str(exc)})
                raise
        if stage == 'preflight':
            print('共通10000分子とViSNetの短い動作確認が完了しました。', flush=True)
            return run_dir
        marker_path = run_dir / 'stages/train.json'
        write_json(marker_path, {'status': 'running', 'targets': TARGETS, 'seeds': [42]})
        try:
            gima3d_visnet.run_training(ctx, graph_context, run_dir, cfg)
            _check_saved_targets(run_dir, ctx['manifest'], cfg)
            write_json(marker_path, {'status': 'passed', 'targets': TARGETS, 'seeds': [42]})
            for module in (gima3d_visnet, parallel):
                source = Path(module.__file__); dest = run_dir / 'source' / source.name
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, dest)
            shutil.copyfile(Path(__file__), run_dir / 'source/gima3d_visnet_run.py')
            seal_visnet(run_dir, root, paper_config, cfg)
        except BaseException as exc:
            write_json(marker_path, {'status': 'failed', 'reason': type(exc).__name__ + ': ' + str(exc)})
            raise
        return run_dir


def _copy_verified(source_root, row, dest, relative=None):
    source = under(source_root, row['path']); target = under(dest, relative or row['path'])
    require(source.is_file() and sha_file(source) == row['sha256'], 'コピー元が変更されています: ' + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    require(sha_file(target) == row['sha256'] and sha_file(source) == row['sha256'],
            '比較集計へのコピー確認に失敗しました: ' + str(target))


def _compare_target_values(gima_root, visnet_root):
    import numpy as np
    for target in TARGETS:
        left = gima_root / 'targets' / target / 'training/xgboost/predictions.npz'
        right = visnet_root / 'targets' / target / 'training/ViSNet/predictions.npz'
        with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
            for key in ('target_names', 'target_units', 'valid_gdb_ids', 'test_gdb_ids', 'valid_target', 'test_target'):
                require(np.array_equal(a[key], b[key]),
                        f'GIMAとViSNetの分子・単位・目的値が異なります: {target} / {key}')


def _relocate_stress(dest):
    path = dest / 'stress/stress_summary.json'; value = read_json(path)
    previous = value.get('result_dir')
    response = dest / 'stress/responses' / value['analysis_hash'][:20]
    require(response.is_dir(), '比較集計へコピーしたstress応答がありません。')
    value['result_dir'] = str(response.resolve())
    write_json(path, value); write_json(response / 'stress_summary.json', value)
    write_json(dest / 'stress/latest.json', {'result_dir': value['result_dir'],
        'analysis_hash': value['analysis_hash'], 'feature_context_sha256': value['feature_context_sha256']})
    return previous


def merge(parallel_root, paper_config, recover_lock_token=None):
    """GIMAの11段階とViSNetの5参照学習を確認し、独立した比較結果を作る。"""
    from gima3d_next import report as report_module
    from gima3d_next.run import make_return_zip
    import gima3d_visnet
    root = Path(parallel_root).resolve()
    with parallel.role_lock(root / 'comparison_merge', recover_lock_token):
        visnet_path = root / 'visnet/visnet_completed.json'
        require(visnet_path.is_file(), 'ViSNetの5物性がまだ完了していません。05の正常終了後に再実行してください。')
        visnet = verify_visnet(visnet_path, paper_config)
        # 既存集計コードをそのまま使用して、GIMAの全担当を確認する。
        # 回復tokenは、存在する明示的なロックだけに適用される。旧04側の
        # 集計ロックが残っている場合にも、表示された同じtokenで回復できる。
        gima_root = parallel.merge(root, paper_config, recover_lock_token)
        gima_done = read_json(gima_root / 'parallel_merged_completed.json')
        gima_identity = read_json(gima_root / 'run_identity.json')
        receipt = read_json(gima_root / 'input_receipt.json')
        reference_gima = visnet['run_identity']['gima_contract']
        require(gima_identity['scientific_identity'] == parallel.scientific_identity(reference_gima),
                'GIMAとViSNetで入力定義・分割・科学計算実装が異なります。')
        require(parallel.scientific_receipt(receipt) == parallel.scientific_receipt(visnet['input_receipt']),
                'GIMAとViSNetで目的値の変換・尺度・物性・入力記録が異なります。')
        environment_checks = {}
        for role, other in gima_identity['worker_run_identities'].items():
            environment_checks[role] = parallel.check_software_pair(
                other['software'], reference_gima['software'], role, 'visnet')
        require(visnet['run_identity']['source_hashes'] == _module_hashes(),
                'ViSNetの学習時と集計時で追加コードが異なります。05・06を同じ配布版に揃えてください。')
        _check_saved_targets(Path(visnet['run_dir']), visnet['input_receipt'], visnet['run_identity']['visnet_config'])
        _compare_target_values(gima_root, Path(visnet['run_dir']))
        contract = {'version': VERSION, 'gima_contract': gima_done['contract'],
                    'visnet_seal_sha256': visnet['seal_sha256'], 'comparison_policy': 'GIMA_5seeds_vs_VisNet_seed42_reference'}
        run_hash = digest(contract); dest = root / 'comparison' / run_hash[:20]
        completed_path = dest / 'comparison_completed.json'
        if completed_path.exists():
            saved = read_json(completed_path)
            require(saved.get('status') == 'passed' and saved.get('contract') == contract,
                    '比較集計の完了条件が一致しません。')
            for row in saved['inventory']:
                path = under(dest, row['path'])
                require(path.is_file() and path.stat().st_size == row['size'] and sha_file(path) == row['sha256'],
                        '比較集計の完了ファイルが変更されています。')
            write_json(root / 'visnet_comparison.json', {'status': 'passed', 'run_dir': str(dest), 'run_hash': run_hash,
                'return_zip': str(dest / 'GIMA3D_Paper5_With_VisNet_Return.zip'), 'synthetic': saved['synthetic']})
            print('比較集計は完了済みです:', dest, flush=True)
            return dest
        dest.mkdir(parents=True, exist_ok=True)
        excluded = {'report', 'return_inventory.json', 'GIMA3D_Paper5_Return.zip',
                    'parallel_merged_completed.json', 'run_identity.json'}
        for row in gima_done['inventory']:
            rel = Path(row['path'])
            if rel.parts[0] in excluded:
                continue
            _copy_verified(gima_root, row, dest)
        for row in visnet['inventory']:
            rel = Path(row['path'])
            if rel.parts[0] == 'targets' and rel.suffix != '.pt':
                _copy_verified(visnet['run_dir'], row, dest, str(Path('baselines/ViSNet') / rel))
            elif rel.parts[0] == 'source':
                _copy_verified(visnet['run_dir'], row, dest, str(Path('source/visnet_reference') / rel.relative_to('source')))
        prior_stress = _relocate_stress(dest)
        write_json(dest / 'workers/gima_aggregate.json', gima_identity)
        write_json(dest / 'workers/gima_completed.json', gima_done)
        write_json(dest / 'workers/visnet/visnet_completed.json', visnet)
        policy = {'gima_seeds': paper_config['seeds'], 'visnet_seeds': [42],
                  'visnet_role': 'single_seed_reference', 'not_a_five_seed_VisNet_comparison': True,
                  'gima_input': '2756_fixed_GIMA_columns', 'visnet_input': 'atomic_numbers_and_same_saved_QM9_DFT_coordinates',
                  'visnet_group_ablation': False, 'same_ids_splits_targets_units': True,
                  'target_data_exactly_equal': True,
                  'runtime_comparison_policy': parallel.RUNTIME_COMPATIBILITY_POLICY,
                  'runtime_checks': environment_checks,
                  'note_ja': 'GIMAは5 seedの平均と標本標準偏差、ViSNetはseed 42の単回参照値です。ViSNetのseed間の標準偏差は評価していません。'}
        write_json(dest / 'comparison_policy.json', policy)
        write_json(dest / 'run_identity.json', {'version': VERSION, 'kind': 'GIMA_and_VisNet_reference_aggregate',
            'contract': contract, 'GIMA': gima_identity, 'ViSNet': visnet['run_identity'],
            'comparison_policy': policy, 'original_stress_result_dir': prior_stress,
            'retained_model_directories': {'GIMA': gima_identity['worker_run_directories'], 'ViSNet': visnet['run_dir']}})
        old_label = report_module.FAMILY_LABELS.get('ViSNet')
        report_module.FAMILY_LABELS['ViSNet'] = 'seed 42 reference'
        try:
            report = report_module.run_report(dest, paper_config)
        finally:
            if old_label is None:
                report_module.FAMILY_LABELS.pop('ViSNet', None)
            else:
                report_module.FAMILY_LABELS['ViSNet'] = old_label
        expected_stages = ({'Stress response'} |
            {f'GIMA-3D prediction / {t}' for t in TARGETS} |
            {f'ViSNet prediction / {t}' for t in TARGETS} |
            {f'Group ablation / {t}' for t in TARGETS})
        stages = report.get('stages', [])
        require(report.get('status') == 'passed' and report.get('all_reported_stages_passed') is True and
                len(stages) == 16 and {s['stage'] for s in stages} == expected_stages and
                all(s['status'] == 'passed' for s in stages),
                'GIMAの11段階とViSNetの5物性、計16段階が揃っていません。')
        html_path = dest / 'report/GIMA3D_Validation_Report.html'
        text = html_path.read_text(encoding='utf-8')
        clarification = ('<section><h2>ViSNet参照値の位置づけ</h2><p>' + policy['note_ja'] +
            '同じ分子・固定分割・目的値変換・評価単位を使用しています。ViSNetは原子番号とQM9の保存済みDFT座標を入力とし、'
            'GIMAの2756列は入力しません。共通入力記録のreflection_policyはGIMA側の規則です。'
            'ViSNetでは元の等変ネットワークのスカラー出力を使用し、GIMA列の鏡映平均は適用しません。'
            'この比較だけから、5 seedで評価したVisNetに対する統計的優越性を結論しません。</p></section>')
        text = text.replace('<h2>物性予測</h2>', clarification + '<h2>物性予測</h2>', 1)
        html_path.write_text(text, encoding='utf-8')
        write_json(dest / 'comparison_status.json', {'status': 'passed', 'all_16_stages_passed': True,
            'stages': stages, 'comparison_policy': policy, 'synthetic': bool(report.get('contains_synthetic_test_data'))})
        original_zip = make_return_zip(dest)
        return_zip = dest / 'GIMA3D_Paper5_With_VisNet_Return.zip'
        original_zip.replace(return_zip)
        inventory = [{'path': str(p.relative_to(dest)), 'size': p.stat().st_size, 'sha256': sha_file(p)}
                     for p in sorted(dest.rglob('*')) if p.is_file() and '.partial' not in p.name and p != completed_path]
        result = {'version': VERSION, 'status': 'passed', 'contract': contract, 'inventory': inventory,
                  'all_16_stages_passed': True, 'synthetic': bool(report.get('contains_synthetic_test_data'))}
        write_json(completed_path, result)
        write_json(root / 'visnet_comparison.json', {'status': 'passed', 'run_dir': str(dest), 'run_hash': run_hash,
            'return_zip': str(return_zip), 'synthetic': result['synthetic']})
        print('GIMA＋ViSNet：全16段階の集計が完了しました。', flush=True)
        print('返送用ZIP:', return_zip, flush=True)
        return dest


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt('停止要求を受け取りました。保存済み結果を保護して終了します。')
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description='GIMAと同じQM9入力によるViSNet参照計算')
    parser.add_argument('--stage', required=True, choices=['preflight', 'train', 'merge'])
    for name in ('input-dir', 'parallel-root', 'local-root', 'config'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--recover-lock-token', default=None)
    args = parser.parse_args()
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('MPLCONFIGDIR', str(Path(args.local_root) / 'matplotlib'))
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    paper_config = read_json(args.config)
    if args.stage == 'merge':
        merge(args.parallel_root, paper_config, args.recover_lock_token)
    else:
        run_worker(args.stage, args.input_dir, args.parallel_root, args.local_root, paper_config, args.recover_lock_token)


if __name__ == '__main__':
    main()
