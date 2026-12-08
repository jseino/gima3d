"""論文 Figure 3 の統一比較。予測用の保存列・訓練尺度をそのまま使う。

GIMA の変形特徴は完了済み 03 のキャッシュを読み、再計算しない。
比較記述子だけを同じ保存分子・座標変形で計算する。最近傍は訓練較正
背景 1,500 分子内の記述的比較であり、物性予測・モデル選択ではない。
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import socket
import time
import uuid
import numpy as np
from gima3d_next import core, stress, baseline

VERSION = 'GIMA3D_PaperCompletion_Stress_v1.1.0'
METHODS = ('GIMA-3D', 'SOAP', 'MBTR', 'HDAD', 'MBDF', 'RDKit-All', 'RDKit-FP+2D')
GIMA_GROUP_ORDER = ('base_even', 'global', 'fixed_polarity', 'bond_polarity',
                     'graph3d', 'angles', 'polar_joint3', 'torsion_even_odd', 'gasteiger')
THRESHOLD = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return core.read_json(Path(path))


def _write(path, value):
    core.write_json(Path(path), value)


def _csv(path, rows):
    require(bool(rows), '空の比較結果は保存できません。')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    from gima3d_next.train import _atomic_bytes
    _atomic_bytes(path, buffer.getvalue().encode('utf-8-sig'))


def _savez(path, **values):
    baseline._atomic_savez(path, **values)


def _signed(value):
    out = dict(value); out['sha256'] = core.digest(value)
    return out


def _check_signed(value):
    require(value.get('sha256') == core.digest({k: v for k, v in value.items() if k != 'sha256'}),
            '保存記録の自己 SHA256 が一致しません。')


def _science(ctx):
    return {key: ctx['summary'][key] for key in
            ('protocol_hash', 'dataset_hash', 'schema_hash', 'feature_matrix_sha256')}


def _gima_folder(ctx, gima_root):
    """run / stress / parallel root のいずれかから単一の一致する完了結果を選ぶ。"""
    from gima3d_parallel import scientific_receipt
    root = Path(gima_root)
    candidates = []
    for p in (root, root / 'stress'):
        if (p / 'stress_preflight.json').is_file():
            candidates.append(p)
    if not candidates:
        candidates = [p.parent for p in root.glob('stress/*/stress/stress_preflight.json')]
    matches = []
    for folder in sorted(set(candidates)):
        try:
            summary = _json(folder / 'stress_summary.json')
            if summary.get('status') != 'passed':
                continue
            pre = _json(folder / 'stress_preflight.json')
            source_hash = pre['feature_context_sha256']
            cache = folder / 'feature_cache' / source_hash[:20]
            source = _json(cache / 'identity.json')
            if (all(source.get(k) == v for k, v in {
                'protocol_hash': ctx['summary']['protocol_hash'],
                'schema_hash': ctx['summary']['schema_hash'],
                'dataset_hash': ctx['summary']['dataset_hash'],
                'matrix_sha256': ctx['summary']['feature_matrix_sha256']}.items())
                    and source.get('input_kind', 'native') == ctx.get('input_kind', 'native')
                    and scientific_receipt({'input_adapter': source.get('input_adapter')})
                    == scientific_receipt({'input_adapter': ctx.get('manifest', {}).get('input_adapter')})):
                matches.append((folder, pre, summary, cache, source))
        except FileNotFoundError:
            continue
    require(len(matches) == 1,
            '同じ固定入力を使用した完了済み GIMA stress が 1 件必要です。'
            '03 の出力フォルダ全体（stress/feature_cache を含む）を指定してください。'
            f'一致候補: {len(matches)}。返送用 ZIP だけでは不足します。')
    folder, pre, summary, cache, source = matches[0]
    require(pre['status'] == 'passed' and core.digest(source) == pre['feature_context_sha256'],
            'GIMA stress の feature identity が不正です。')
    require(source['stress_module_sha256'] == core.sha_file(stress.__file__),
            'GIMA stress の科学コードが同梱版と一致しません。')
    selection = _json(cache / 'cohort_selection.json')
    _check_signed(selection)
    require(selection['sha256'] == pre['cohort_selection_sha256'], 'GIMA cohort SHA256 が不一致です。')
    require(selection['cohorts'] == pre['cohorts'] == summary['cohorts'], 'GIMA cohort が不一致です。')
    require(summary['feature_context_sha256'] == pre['feature_context_sha256'] and
            summary['completed_stages'] == ['local', 'torsion', 'mirror'], 'GIMA stress が未完了です。')
    require(summary['stress_config'] == pre['stress_config'], 'GIMA stress 設定が不一致です。')
    if ctx['summary'].get('mode') == 'paper':
        require(pre['stress_config'] == stress._settings({}, len(ctx['splits']['train'])),
                '元論文検証の固定 stress 件数・変形グリッドと一致しません。')
    expected = {k: v for k, v in pre['stress_config'].items() if k != 'prediction_responses'}
    require(source['stress_config'] == expected, 'GIMA stress source 設定が不一致です。')
    train_ids = {int(ctx['gdb_ids'][i]) for i in ctx['splits']['train']}
    for stage, ids in selection['cohorts'].items():
        require(len(ids) == len(set(ids)) and set(ids).issubset(train_ids), 'stress cohort が訓練集合外です。')
        require(len(ids) == pre['stress_config']['n_' + stage], 'stress cohort 件数が不一致です。')
    require(selection['cohorts']['background'] == list(ctx['dataset']['calibration_ids'])[:pre['stress_config']['n_background']],
            '最近傍比較の背景分子が固定訓練較正集合と一致しません。')
    return {'folder': folder, 'preflight': pre, 'summary': summary, 'cache': cache,
            'source': source, 'selection': selection}


def _gima_records(ctx, info):
    cohorts = info['selection']['cohorts']
    wanted = sorted(set(sum((cohorts[s] for s in ('local', 'torsion', 'mirror')), [])))
    saved, audit = baseline.read_molecule_records(ctx, wanted)
    rows = []
    for stage in ('local', 'torsion', 'mirror'):
        stage_hash = core.digest({'source_hash': info['preflight']['feature_context_sha256'],
                                 'cohort_sha256': info['selection']['sha256'], 'stage': stage})
        for gid in cohorts[stage]:
            loaded = stress._load_feature_record(info['cache'] / stage, gid, stage_hash,
                        saved[gid]['molecule']['input_hash'], len(ctx['schema']['names']))
            require(loaded is not None, f'GIMA の完了キャッシュがありません: {stage} GDB{gid}')
            values, meta = loaded
            require(meta['stage'] == stage, 'GIMA stress キャッシュの stage が不一致です。')
            cfg = info['preflight']['stress_config']
            kinds = ('noise', 'stretch', 'bend') if stage == 'local' else (stage,)
            expected_points = [(kind, float(level)) for kind in kinds for level in
                (cfg[kind + '_levels'] if stage == 'local' else cfg['torsion_angles_deg'] if stage == 'torsion' else [1.])]
            require([(p['kind'], float(p['level'])) for p in meta['points']] == expected_points,
                    'GIMA stress の変形点グリッドが一致しません。')
            for kind in kinds:
                statuses = {p['status'] for p in meta['points'] if p['kind'] == kind}
                require(statuses == {'checked'} or (stage == 'local' and statuses == {'not_applicable'}),
                        '同じ変形曲線の途中で対象分子が変わっています。')
            rows.append((stage, gid, values, meta))
    return saved, rows, audit


def stage_columns(method, ctx, schema=None):
    """予測で残した列だけを段階追加。各段階で再 fit・再標準化しない。"""
    if method == 'GIMA-3D':
        require(set(ctx['groups']) == set(GIMA_GROUP_ORDER), 'GIMA の 9 情報群が一致しません。')
        stages = {}; columns = []
        for i, group in enumerate(GIMA_GROUP_ORDER, 1):
            columns.extend(map(int, ctx['groups'][group]))
            stages[f'S{i}_{group}' if i < 9 else 'Full'] = list(columns)
        return stages
    raw_to_selected = {int(raw): j for j, raw in enumerate(schema['raw_column_indices'])}
    given = schema['engine_schema'].get('stages', {})
    stages = {}
    for name, raw in given.items():
        columns = [raw_to_selected[int(i)] for i in raw if int(i) in raw_to_selected]
        if columns:
            stages[str(name)] = columns
    require(bool(stages), '比較記述子の階層定義がありません。')
    all_columns = list(range(len(schema['names'])))
    if not any(sorted(set(v)) == all_columns for v in stages.values()):
        stages['Full'] = all_columns
    for name, cols in stages.items():
        require(len(cols) == len(set(cols)) and all(0 <= i < len(all_columns) for i in cols),
                '比較記述子の段階列が不正です: ' + name)
    return stages


def _load_method(ctx, external_root, method):
    if method == 'GIMA-3D':
        mean = np.asarray(ctx['descriptor'].mean, dtype=np.float64)
        scale = np.asarray(ctx['descriptor'].scale, dtype=np.float64)
        raw = np.asarray(ctx['raw_X'], dtype=np.float64)
        return {'raw_full': raw, 'X': (raw - mean) / scale, 'mean': mean, 'scale': scale,
                'keep': np.arange(raw.shape[1]), 'stages': stage_columns(method, ctx),
                'engine': None, 'feature_identity': {'input': ctx['manifest']},
                'quantization_steps': np.zeros(raw.shape[1]), 'display_name': 'GIMA-3D',
                'raw_parity': np.asarray(ctx['mirror_signs'], dtype=float)}
    from gima3d_external_run import load_complete_features
    from gima3d_external_features import Engine
    raw_full, ext, schema, run_dir = load_complete_features(ctx, external_root, method)
    engine = Engine(method)
    require(engine.schema() == schema['engine_schema'], '比較記述子の engine schema が保存時と異なります。')
    sealed = Path(run_dir) / 'features' / 'completed.json'
    raw_steps = np.asarray(engine.quantization_steps() if hasattr(engine, 'quantization_steps')
                           else np.zeros(raw_full.shape[1]), dtype=np.float64)
    require(raw_steps.shape == (raw_full.shape[1],) and np.isfinite(raw_steps).all()
            and (raw_steps >= 0).all(), '記述子の丸め幅の定義が不正です。')
    return {'raw_full': np.asarray(raw_full, dtype=np.float64), 'X': np.asarray(ext['X'], dtype=np.float64),
            'mean': np.asarray(schema['mean'], dtype=np.float64),
            'scale': np.asarray(schema['scale'], dtype=np.float64),
            'keep': np.asarray(schema['raw_column_indices'], dtype=int),
            'stages': stage_columns(method, ctx, schema), 'engine': engine,
            'quantization_steps': raw_steps[np.asarray(schema['raw_column_indices'], dtype=int)],
            'display_name': engine.identity().get('display_name', method),
            'feature_identity': {'engine': engine.identity(), 'completed_sha256': core.sha_file(sealed),
                                 'schema_sha256': core.digest(schema)},
            'raw_parity': np.asarray(schema['engine_schema']['parity'], dtype=float)}


def _quantization_bounds(data):
    """丸め前の二つのベクトルとの差の誤差上界。観測した距離は補正しない。"""
    step = np.asarray(data.get('quantization_steps', np.zeros(len(data['scale']))), dtype=np.float64)
    scale = np.asarray(data['scale'], dtype=np.float64)
    require(step.shape == scale.shape and np.isfinite(step).all() and (step >= 0).all()
            and np.isfinite(scale).all() and (scale > 0).all(), '丸め幅を訓練尺度へ写す際の定義が不正です。')
    return {name: float(np.sqrt(np.mean((step[cols] / scale[cols]) ** 2)))
            for name, cols in data['stages'].items()}


def _identity(ctx, info, method, data):
    return {'version': VERSION, 'method': method, 'science': _science(ctx),
            'module_sha256': core.sha_file(__file__), 'feature_identity': data['feature_identity'],
            'stages': data['stages'], 'gima_source_sha256': info['preflight']['feature_context_sha256'],
            'cohort_sha256': info['selection']['sha256'], 'stress_config': info['preflight']['stress_config'],
            'distance': 'RMS_of_prediction_training_standardized_retained_columns',
            'torsion_pair_eligible_minimum_degrees': 30., 'collision_threshold': THRESHOLD,
            'background_population': 'fixed_1500_training_calibration_ids_within_population_nearest_nonself',
            'training': False, 'test_labels_used': False,
            'quantization_rms_bounds': _quantization_bounds(data),
            'quantization_policy': 'raw_values_and_distances_unchanged; bound=sqrt(mean((raw_step/training_scale)^2)); resolvable_if_distance>bound+collision_threshold'}


def _folder(external_root, method, identity):
    return Path(external_root) / 'stress_comparison' / method / core.digest(identity)[:20]


@contextmanager
def _lock(folder, token=''):
    folder.mkdir(parents=True, exist_ok=True); path = folder / 'running.lock.json'
    if token:
        require(path.is_file(), '回復対象のロックがありません。')
        previous = _json(path)
        require(previous['token'] == token, 'ロック回復 token が一致しません。')
        path.unlink()
    current = {'token': uuid.uuid4().hex, 'pid': os.getpid(), 'host': socket.gethostname()}
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('同じ比較担当が実行中、または中断ロックが残っています。元の処理が停止した場合だけ '
                           '--recover-lock-token に次の値を指定: ' + _json(path)['token']) from None
    with os.fdopen(fd, 'w') as stream:
        json.dump(current, stream)
    try:
        yield
    finally:
        if path.is_file() and _json(path).get('token') == current['token']:
            path.unlink()


def _invariance(engine, saved, gids):
    from gima3d_fixed.molecule import Molecule
    from gima3d_external_run import numeric_tolerance
    parity = np.asarray(engine.schema()['parity'], dtype=float)
    rtol, atol, tolerance = numeric_tolerance(engine, len(parity))
    rows = []
    for gid in gids:
        mol = Molecule.from_dict(saved[gid]['molecule'])
        original = np.asarray(engine.describe(mol), dtype=np.float64)
        require(original.shape == parity.shape and np.isfinite(original).all(), '短い比較で記述子が不正です。')
        for kind in ('rigid', 'permutation', 'mirror'):
            transformed, audit = mol.deform(kind, 1., seed=42)
            require(transformed is not None and audit['valid'], '不変性用の変形に失敗しました。')
            value = np.asarray(engine.describe(transformed), dtype=np.float64)
            require(value.shape == parity.shape and np.isfinite(value).all(), '不変性検査の変換後特徴に非有限値または次元不一致があります。')
            expected = original * parity if kind == 'mirror' else original
            maximum = float(np.max(np.abs(value - expected), initial=0.))
            mismatches = np.flatnonzero(~np.isclose(value, expected, rtol=rtol, atol=atol))
            if len(mismatches):
                examples = [{'feature': engine.schema()['names'][int(j)],
                             'expected': float(expected[j]), 'observed': float(value[j])}
                            for j in mismatches[:5]]
                raise ValueError(f'{engine.method} GDB{gid} {kind}: 不変性・鏡映則の短い検証に失敗しました'
                                 f'（最大差 {maximum}）。' + json.dumps(examples, ensure_ascii=False))
            rows.append({'gdb_id': int(gid), 'transformation': kind, 'max_abs_difference': maximum,
                         'relative_tolerance': rtol, 'maximum_absolute_tolerance': float(atol.max()),
                         'tolerance_sha256': core.digest(tolerance), 'tolerance_reason': tolerance['reason'],
                         'status': 'passed'})
    return rows


def preflight(ctx, external_root, gima_stress_root, methods=METHODS):
    """長い特徴生成前にも実行可。失敗・未完成を列挙し、計算を開始しない。"""
    require(methods and len(methods) == len(set(methods)) and set(methods).issubset(METHODS), '担当 method が不正です。')
    info = _gima_folder(ctx, gima_stress_root)
    saved, records, audit = _gima_records(ctx, info)
    gids = list(info['selection']['cohorts']['local'][:2])
    extra = [g for g in info['selection']['cohorts']['mirror'] if g not in gids]
    if extra: gids.append(extra[0])
    rows = []
    for method in methods:
        checks = []
        try:
            if method != 'GIMA-3D':
                from gima3d_external_features import Engine
                checks = _invariance(Engine(method), saved, gids)
            try:
                data = _load_method(ctx, external_root, method)
            except FileNotFoundError as exc:
                rows.append({'method': method, 'feature_status': 'not_ready', 'reason': str(exc), 'invariance': checks})
                continue
            identity = _identity(ctx, info, method, data)
            folder = _folder(external_root, method, identity); folder.mkdir(parents=True, exist_ok=True)
            result = _signed({'status': 'passed', 'identity': identity, 'n_gima_records_checked': len(records),
                              'n_invariance_parents': len(gids) if checks else 0, 'invariance': checks,
                              'input_audit': audit})
            _write(folder / 'preflight.json', result)
            rows.append({'method': method, 'feature_status': 'ready', 'path': str(folder), 'invariance': checks})
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            rows.append({'method': method, 'feature_status': 'failed',
                         'reason': type(exc).__name__ + ': ' + str(exc), 'invariance': checks})
    result = {'status': 'failed' if any(row['feature_status'] == 'failed' for row in rows) else 'passed',
              'ready_for_run': all(row['feature_status'] == 'ready' for row in rows),
              'methods': rows, 'gima_cache_records_checked': len(records), 'science': _science(ctx)}
    diagnostic_key = core.digest({'science': _science(ctx), 'methods': list(methods)})[:20]
    _write(Path(external_root) / 'stress_comparison' / 'preflight_diagnostics' / (diagnostic_key + '.json'), result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def _changed(mol, stage, point, meta, cfg, cutoff):
    kind, level = point['kind'], point['level']
    if point.get('is_baseline'):
        return mol
    if stage == 'torsion':
        changed, audits = mol.torsion_scan(meta['torsion_spec'], [level], cutoff=cutoff)
        transformed, audit = changed[0], audits[0]
    else:
        spec = None if kind in ('noise', 'mirror') else meta['local_spec'][kind]
        noise_seed = int(np.random.SeedSequence([cfg['seed'], mol.gdb_id]).generate_state(1)[0])
        transformed, audit = mol.deform(kind, level, spec, noise_seed, cutoff)
    require(transformed is not None and audit['valid'], '比較記述子用の構造変形に失敗しました。')
    require(audit['transformed_input_hash'] == point['audit']['transformed_input_hash'],
            '比較記述子と GIMA の変形構造が同一ではありません。')
    return transformed


def _external_record(ctx, data, saved, stage, gid, gima_meta, folder, identity):
    from gima3d_fixed.molecule import Molecule
    record_dir = folder / 'feature_cache' / stage; record_dir.mkdir(parents=True, exist_ok=True)
    identity_hash = core.digest(identity)
    loaded = stress._load_feature_record(record_dir, gid, identity_hash,
                saved['molecule']['input_hash'], len(data['mean']))
    if loaded is not None:
        values, meta = loaded
        require(meta['source_gima_artifact_sha256'] == gima_meta['artifact_sha256'],
                '再開記録の元 GIMA 変形が異なります。')
        return values, meta
    row = list(ctx['gdb_ids']).index(gid)
    mol = Molecule.from_dict(saved['molecule'])
    original = data['engine'].describe(mol)
    require(np.allclose(original, data['raw_full'][row], rtol=1e-10, atol=1e-10),
            f'{identity["method"]} GDB{gid}: 予測用に保存した特徴との照合に失敗しました。')
    points = gima_meta['points']; values = []
    cutoff = float(ctx['descriptor'].basis['cutoff'])
    cfg = identity['stress_config']
    from gima3d_external_run import numeric_tolerance
    rtol, atol, _ = numeric_tolerance(data['engine'], len(data['raw_parity']))
    for p in points:
        if p['status'] != 'checked':
            continue
        if p.get('is_baseline'):
            z = data['X'][row].copy()
        else:
            changed = _changed(mol, stage, p, gima_meta, cfg, cutoff)
            raw = np.asarray(data['engine'].describe(changed), dtype=np.float64)
            require(raw.shape == data['raw_parity'].shape and np.isfinite(raw).all(),
                    '変形後の全生特徴に形状不一致または非有限値があります。')
            if stage == 'mirror':
                require(np.allclose(raw, np.asarray(original) * data['raw_parity'], rtol=rtol, atol=atol),
                        '鏡映構造の実計算と定義した偶奇則が一致しません。')
            z = (raw[data['keep']] - data['mean']) / data['scale']
        require(z.shape == data['mean'].shape and np.isfinite(z).all(), '変形特徴に形状不一致・非有限値があります。')
        values.append(z)
    meta = {**gima_meta, 'context_sha256': identity_hash, 'n_columns': len(data['mean']),
            'source_gima_artifact_sha256': gima_meta['artifact_sha256'],
            'baseline_raw_max_abs_difference': float(np.max(np.abs(original - data['raw_full'][row]), initial=0.))}
    meta.pop('npz_sha256', None); meta.pop('artifact_sha256', None)
    values = np.asarray(values, dtype=np.float64)
    meta = stress._save_feature_record(record_dir, gid, values, meta)
    return values, meta


def nearest_neighbors(X, stages, rows, gdb_ids):
    """自己を除外。RMS 距離を分子ごとに求め、1% 分位点を別に集計する。"""
    from scipy.spatial.distance import cdist
    x = np.asarray(X, dtype=np.float64)[np.asarray(rows, dtype=int)]
    require(len(x) >= 2 and np.isfinite(x).all(), '最近傍背景集合が不正です。')
    per_molecule, summary = [], []
    for name, cols in stages.items():
        data = np.asarray(x[:, cols], order='C'); distances = []; neighbors = []
        for start in range(0, len(data), 128):
            stop = min(start + 128, len(data))
            d2 = cdist(data[start:stop], data, metric='sqeuclidean') / len(cols)
            d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
            neighbor = np.argmin(d2, axis=1)
            distances.extend(np.sqrt(d2[np.arange(stop - start), neighbor]).tolist())
            neighbors.extend(neighbor.tolist())
        require(np.isfinite(distances).all(), '最近傍距離が有限ではありません。')
        per_molecule.extend({'stage': name, 'gdb_id': int(gdb_ids[int(rows[i])]),
                             'nearest_gdb_id': int(gdb_ids[int(rows[neighbors[i]])]),
                             'nearest_nonself_rms_distance': float(distances[i])} for i in range(len(rows)))
        summary.append({'stage': name, 'n_columns': len(cols), 'n_background': len(rows),
                        'nearest_distance_p01': float(np.quantile(distances, .01)),
                        'nearest_distance_median': float(np.median(distances)),
                        'intermolecular_collision_fraction': float(np.mean(np.asarray(distances) <= THRESHOLD))})
    return per_molecule, summary


def _summarize(data, ctx, records):
    stages = data['stages']; by_id = {int(gid): i for i, gid in enumerate(ctx['gdb_ids'])}
    bounds = _quantization_bounds(data)
    responses, torsions = [], []
    for stage, gid, values, meta in records:
        z0 = data['X'][by_id[gid]]
        for p in meta['points']:
            if p['status'] != 'checked':
                continue
            delta = values[p['z_row']] - z0
            for name, cols in stages.items():
                distance = float(np.sqrt(np.mean(delta[cols] ** 2)))
                responses.append({'stage': name, 'gdb_id': gid, 'kind': p['kind'], 'level': p['level'],
                                  'n_columns': len(cols), 'rms_distance': distance,
                                  'quantization_rms_bound': bounds[name],
                                  'exceeds_quantization_bound': distance > bounds[name] + THRESHOLD})
        if stage == 'torsion':
            torsions.extend(stress._torsion_pair_metrics(gid, values, meta['points'], stages))
    curve = []
    keys = sorted(set((p['stage'], p['kind'], p['level']) for p in responses))
    for stage, kind, level in keys:
        values = [p['rms_distance'] for p in responses if (p['stage'], p['kind'], p['level']) == (stage, kind, level)]
        curve.append({'stage': stage, 'kind': kind, 'level': level, **stress._stats(values),
                      'quantization_rms_bound': bounds[stage]})
    paper = []
    for name, cols in stages.items():
        tr = [p for p in torsions if p['group'] == name]
        mirror = [p['rms_distance'] for p in responses if p['stage'] == name and p['kind'] == 'mirror']
        require(tr and mirror, 'Figure 3 の torsion・mirror 対象が不足しています。')
        denominator = sum(p['n_collision_eligible_pairs'] for p in tr)
        row = {'stage': name, 'n_columns': len(cols), 'n_torsion_parents': len(tr),
               'torsion_amplitude_median': float(np.median([p['torsion_amplitude'] for p in tr])),
               'torsion_responsive_fraction': float(np.mean([p['torsion_responsive'] for p in tr])),
               'torsion_collision_rate': sum(p['n_collision_pairs'] for p in tr) / denominator,
               'n_torsion_collision_eligible_pairs': denominator,
               'n_mirror_parents': len(mirror), 'mirror_distance_median': float(np.median(mirror)),
               'mirror_collision_rate': float(np.mean(np.asarray(mirror) <= THRESHOLD)),
               'quantization_rms_bound': bounds[name],
               'mirror_above_quantization_bound_fraction': float(np.mean(np.asarray(mirror) > bounds[name] + THRESHOLD)),
               'torsion_above_quantization_bound_fraction': float(np.mean(
                   np.asarray([p['torsion_amplitude'] for p in tr]) > bounds[name] + THRESHOLD))}
        for kind in ('noise', 'stretch', 'bend'):
            subset = [p for p in curve if p['stage'] == name and p['kind'] == kind]
            require(bool(subset), '局所変形の応答が不足しています: ' + kind)
            item = max(subset, key=lambda p: p['level'])
            row[kind + '_max_level'] = item['level']
            row[kind + '_distance_median_at_max'] = item['median']
        paper.append(row)
    return responses, torsions, curve, paper


def _plot(folder, method, paper):
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    names = [p['stage'] for p in paper]
    with plt.rc_context({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12}):
        fig, axes = plt.subplots(1, 2, figsize=(max(10, .9 * len(names)), 4.5), constrained_layout=True)
        for ax, key, title in zip(axes, ('torsion_amplitude_median', 'mirror_distance_median'),
                                  ('Torsion response', 'Mirror response')):
            ax.plot(range(len(names)), [p[key] for p in paper], 'o-')
            if any(p['quantization_rms_bound'] > 0 for p in paper):
                ax.plot(range(len(names)), [p['quantization_rms_bound'] for p in paper], '--',
                        color='gray', label='Rounding bound')
                ax.legend(fontsize=10)
            ax.set_xticks(range(len(names)), names, rotation=45, ha='right')
            ax.set_ylabel('Median standardized RMS distance'); ax.set_title(title)
            ax.grid(alpha=.2)
        fig.suptitle(method)
        fig.savefig(folder / 'figure3_hierarchy.png', dpi=220)
        fig.savefig(folder / 'figure3_hierarchy.pdf')
        plt.close(fig)


def run(ctx, external_root, gima_stress_root, methods=METHODS, recover_lock_token=''):
    require(methods and len(methods) == len(set(methods)) and set(methods).issubset(METHODS), '担当 method が不正です。')
    info = _gima_folder(ctx, gima_stress_root)
    saved, gima_records, audit = _gima_records(ctx, info)
    # 選択した担当が全部準備済みであることを、最初の変形特徴計算より前に確認する。
    # 1 担当ずつ読むことで、6 種の全行列を同時にメモリへ保持しない。
    for method in methods:
        candidate = _load_method(ctx, external_root, method)
        expected = _identity(ctx, info, method, candidate)
        path = _folder(external_root, method, expected) / 'preflight.json'
        pre = _json(path); _check_signed(pre)
        require(pre['status'] == 'passed' and pre['identity'] == expected,
                '選択した全担当の予測用特徴生成と短い検証を先に完了させてください。')
        del candidate
    print('選択した全担当の予測用特徴と短い検証を照合しました。', flush=True)
    output = []
    for method in methods:
        require(method in METHODS, '未知の比較担当です。')
        data = _load_method(ctx, external_root, method)
        identity = _identity(ctx, info, method, data)
        folder = _folder(external_root, method, identity)
        pre = _json(folder / 'preflight.json'); _check_signed(pre)
        require(pre['status'] == 'passed' and pre['identity'] == identity,
                '同じ設定の短い検証を先に正常終了させてください。')
        if (folder / 'complete.json').is_file():
            output.append(_verify_one(ctx, info, external_root, method)); continue
        with _lock(folder, recover_lock_token):
            recover_lock_token = ''
            _write(folder / 'identity.json', identity)
            records = []
            for j, (stage, gid, gima_values, gima_meta) in enumerate(gima_records, 1):
                if method == 'GIMA-3D':
                    values, meta = gima_values, gima_meta
                else:
                    values, meta = _external_record(ctx, data, saved[gid], stage, gid, gima_meta, folder, identity)
                records.append((stage, gid, values, meta))
                if j % 10 == 0 or j == len(gima_records):
                    print(f'{method}: 比較 stress {j}/{len(gima_records)}', flush=True)
            responses, torsions, curve, paper = _summarize(data, ctx, records)
            by_id = {int(gid): i for i, gid in enumerate(ctx['gdb_ids'])}
            background = [by_id[gid] for gid in info['selection']['cohorts']['background']]
            print(f'{method}: 最近傍距離（固定訓練背景 {len(background)} 分子）', flush=True)
            neighbors, neighbor_summary = nearest_neighbors(data['X'], data['stages'], background, ctx['gdb_ids'])
            neighbor_by_stage = {p['stage']: p for p in neighbor_summary}
            for row in paper:
                row.update({k: v for k, v in neighbor_by_stage[row['stage']].items() if k not in ('stage', 'n_columns')})
                row['nearest_distance_p01_lower_after_rounding'] = max(
                    0., row['nearest_distance_p01'] - row['quantization_rms_bound'])
            for name, rows in [('responses_per_molecule.csv', responses), ('torsion_pairs.csv', torsions),
                               ('response_curves.csv', curve), ('nearest_neighbors.csv', neighbors),
                               ('figure3_table.csv', paper)]:
                _csv(folder / name, rows)
            _plot(folder, data['display_name'], paper)
            _write(folder / 'figure3_table.json', paper)
            artifacts = {name: core.sha_file(folder / name) for name in
                         ('identity.json', 'preflight.json', 'responses_per_molecule.csv', 'torsion_pairs.csv',
                          'response_curves.csv', 'nearest_neighbors.csv', 'figure3_table.csv', 'figure3_table.json',
                          'figure3_hierarchy.png', 'figure3_hierarchy.pdf')}
            cached_records = [{'stage': stage, 'gdb_id': gid, 'artifact_sha256': meta['artifact_sha256']}
                              for stage, gid, _, meta in records]
            complete = _signed({'status': 'passed', 'identity_sha256': core.digest(identity), 'method': method,
                                'n_parent_stage_records': len(records), 'n_stages': len(data['stages']),
                                'cohorts': info['selection']['cohorts'], 'files': artifacts, 'cache_records': cached_records,
                                'input_audit': audit, 'summary': paper,
                                'interpretation': '変形応答と訓練背景内の分離。変形構造の物性予測精度ではない。'})
            _write(folder / 'complete.json', complete)
        output.append(_verify_one(ctx, info, external_root, method))
    return {'status': 'passed', 'methods': output}


def _verify_one(ctx, info, external_root, method):
    data = _load_method(ctx, external_root, method); identity = _identity(ctx, info, method, data)
    folder = _folder(external_root, method, identity)
    complete = _json(folder / 'complete.json'); _check_signed(complete)
    require(complete['status'] == 'passed' and complete['identity_sha256'] == core.digest(identity),
            '比較 stress 完了記録の identity が一致しません。')
    require(_json(folder / 'identity.json') == identity, '比較 stress の設定が一致しません。')
    require(complete['cohorts'] == info['selection']['cohorts'], '比較 stress の対象分子が一致しません。')
    expected_artifacts = {'identity.json', 'preflight.json', 'responses_per_molecule.csv', 'torsion_pairs.csv',
                          'response_curves.csv', 'nearest_neighbors.csv', 'figure3_table.csv', 'figure3_table.json',
                          'figure3_hierarchy.png', 'figure3_hierarchy.pdf'}
    require(set(complete['files']) == expected_artifacts, '比較 stress の成果物一覧が不完全です。')
    pre = _json(folder / 'preflight.json'); _check_signed(pre)
    require(pre['identity'] == identity and pre['status'] == 'passed', '比較 stress の短い検証が一致しません。')
    for name, expected in complete['files'].items():
        require('/' not in name and '\\' not in name and (folder / name).is_file()
                and core.sha_file(folder / name) == expected, '比較 stress 保存ファイルの SHA256 が不一致: ' + name)
    expected_records = [(s, g) for s in ('local', 'torsion', 'mirror') for g in info['selection']['cohorts'][s]]
    require([(r['stage'], r['gdb_id']) for r in complete['cache_records']] == expected_records,
            '比較 stress の完了キャッシュ対象に不足・重複があります。')
    summary = _json(folder / 'figure3_table.json')
    require(summary == complete['summary'] and [r['stage'] for r in summary] == list(data['stages']),
            '比較 stress の段階別集計が不足または不一致です。')
    for row in summary:
        require(row['n_columns'] == len(data['stages'][row['stage']]) and
                row['n_torsion_parents'] == len(info['selection']['cohorts']['torsion']) and
                row['n_mirror_parents'] == len(info['selection']['cohorts']['mirror']) and
                row['n_background'] == len(info['selection']['cohorts']['background']), '比較 stress の件数が不一致です。')
    # 書換えだけでなくキャッシュそのものも検査。GIMA は既存キャッシュを読み取り専用で検査する。
    saved, gima_records, _ = _gima_records(ctx, info)
    gima_by_key = {(s, g): meta for s, g, _, meta in gima_records}
    for row in complete['cache_records']:
        key = (row['stage'], row['gdb_id'])
        if method == 'GIMA-3D':
            meta = gima_by_key[key]
        else:
            loaded = stress._load_feature_record(folder / 'feature_cache' / row['stage'], row['gdb_id'],
                core.digest(identity), saved[row['gdb_id']]['molecule']['input_hash'], len(data['mean']))
            require(loaded is not None, '比較 stress の完了キャッシュが欠落しています。')
            _, meta = loaded
            require(meta['points'] == gima_by_key[key]['points'], '比較 stress の変形点定義が GIMA と不一致です。')
            require(meta['source_gima_artifact_sha256'] == gima_by_key[key]['artifact_sha256'], 'GIMA 変形との対応が不一致です。')
        require(meta['artifact_sha256'] == row['artifact_sha256'], '比較 stress のキャッシュ SHA256 が不一致です。')
    return {'method': method, 'display_name': data['display_name'],
            'engine_identity': data['engine'].identity() if data['engine'] is not None else {'display_name':'GIMA-3D'},
            'status': 'passed', 'path': str(folder), 'summary': summary,
            'complete_sha256': core.sha_file(folder / 'complete.json')}


def verify_completion_stress(ctx, external_root, gima_stress_root, output_root=None, methods=METHODS):
    require(methods and len(methods) == len(set(methods)) and set(methods).issubset(METHODS), '担当 method が不正です。')
    info = _gima_folder(ctx, gima_stress_root); rows = []
    for method in methods:
        try:
            rows.append(_verify_one(ctx, info, external_root, method))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            rows.append({'method': method, 'status': 'incomplete', 'reason': type(exc).__name__ + ': ' + str(exc)})
    return {'status': 'passed' if all(row['status'] == 'passed' for row in rows) else 'incomplete',
            'methods': rows, 'required_methods': len(methods)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('preflight', 'run', 'verify'), required=True)
    for name in ('input-dir', 'external-root', 'parallel-root', 'local-root', 'config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    parser.add_argument('--recover-lock-token', default='')
    args = parser.parse_args(); config = _json(args.config)
    ctx = core.load_context(args.input_dir, args.local_root, config)
    if args.stage == 'preflight':
        result = preflight(ctx, args.external_root, args.parallel_root, args.methods)
    elif args.stage == 'run':
        result = run(ctx, args.external_root, args.parallel_root, args.methods, args.recover_lock_token)
    else:
        result = verify_completion_stress(ctx, args.external_root, args.parallel_root, methods=args.methods)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if args.stage in ('verify', 'preflight') and (result['status'] != 'passed'
            or (args.stage == 'preflight' and not result['ready_for_run'])):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
