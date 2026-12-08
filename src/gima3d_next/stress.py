"""固定したGIMA-3D列を用いた構造摂動への応答。

元のDFT物性値を変形構造の正解として扱わない。出力は感度・応答であり、
変形後構造の予測精度ではない。入力checkpointは読み取り専用で使う。
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import csv
import gzip
import hashlib
import json
import platform
import time

import numpy as np

VERSION = 'GIMA3D_stress_response_paper_v2'
KINDS = ('noise', 'stretch', 'bend', 'torsion', 'mirror')
DEFAULTS = {
    'n_background': 1500, 'n_local': 40, 'n_torsion': 150, 'n_mirror': 250, 'seed': 42,
    'noise_levels': [0., .0001, .0003, .001, .003, .01],
    'stretch_levels': [0., .0001, .001, .01, .05],
    'bend_levels': [0., .01, .1, 1., 5.],
    'torsion_angles_deg': list(range(-180, 180, 15)),
    'prediction_responses': False,
}



def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_bytes(_json_bytes(value)); temp.replace(path)


def _write_csv(path, rows, fields):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    temp.replace(path)


def _settings(config, n_available):
    given = config.get('stress', {})
    if not isinstance(given, dict):
        raise TypeError('stress設定はdictで指定してください。')
    unknown = set(given) - set(DEFAULTS) - {'enabled'}
    if unknown:
        raise ValueError('未知のstress設定です: ' + ', '.join(sorted(unknown)))
    if 'enabled' in given and given['enabled'] is not True:
        raise ValueError('run_stress呼び出し時はstress.enabled=Trueが必要です。')
    cfg = {**DEFAULTS, **{k: v for k, v in given.items() if k != 'enabled'}}
    for key in ('n_background', 'n_local', 'n_torsion', 'n_mirror'):
        n = cfg[key]
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= n_available:
            raise ValueError(f'{key}は1〜{n_available}の整数で指定してください。')
    if cfg['n_local'] > cfg['n_background']:
        raise ValueError('局所変形分子数は背景分子数以下にしてください。')
    if isinstance(cfg['seed'], bool) or not isinstance(cfg['seed'], int) or cfg['seed'] < 0:
        raise ValueError('stress乱数シードには非負整数が必要です。')
    if not isinstance(cfg['prediction_responses'], bool):
        raise ValueError('prediction_responsesにはboolが必要です。')
    for key in ('noise_levels', 'stretch_levels', 'bend_levels', 'torsion_angles_deg'):
        values = cfg[key]
        if not isinstance(values, (list, tuple)) or not values or any(isinstance(v, bool) for v in values):
            raise ValueError(key + 'には数値列が必要です。')
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all() or len(np.unique(values)) != len(values):
            raise ValueError(key + 'は有限・重複なし・1次元の列にしてください。')
        if key != 'torsion_angles_deg' and (not np.any(values == 0.) or np.any(values < 0)):
            raise ValueError('局所変形強度は0を含む非負の列にしてください。')
        if key == 'torsion_angles_deg' and (np.any(values < -180) or np.any(values >= 180) or len(values) < 2):
            raise ValueError('絶対二面角は[-180,180)度の異なる2点以上で指定してください。')
        cfg[key] = sorted(float(v) for v in values)
    return cfg


def read_saved_inputs(input_dir, gdb_ids, expected_context=None, *, input_kind='native'):
    """既存入力の必要チャンクを一度ずつ検査して読む。原本へは書き込まない。"""
    if input_kind == 'historical-paper':
        from gima3d.paper_input import read_historical_inputs
        return read_historical_inputs(input_dir, gdb_ids, expected_context)
    if input_kind != 'native':
        raise ValueError('不明な入力種別です。')
    folder = Path(input_dir) / 'checkpoints' / 'inputs'
    manifest_path = folder / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('stress用の共通入力がありません。元の結果フォルダ全体（checkpoints/inputsを含む）を指定してください。')
    manifest = json.loads(manifest_path.read_bytes())
    required = {'schema', 'namespace', 'context', 'context_sha256', 'gdb_ids', 'chunk_size', 'identity_sha256'}
    if set(manifest) != required or manifest['schema'] != 'GIMA3D_RecordStore_v1' or manifest['namespace'] != 'inputs':
        raise ValueError('入力checkpointのmanifest形式が一致しません。')
    identity = {k: v for k, v in manifest.items() if k != 'identity_sha256'}
    if _digest(identity) != manifest['identity_sha256'] or _digest(manifest['context']) != manifest['context_sha256']:
        raise ValueError('入力checkpointのmanifest識別情報が一致しません。')
    if expected_context is not None and manifest['context'] != expected_context:
        raise ValueError('入力checkpointの分子集合・プロトコルが検証済み結果と一致しません。')
    ids = manifest['gdb_ids']; wanted = set(gdb_ids)
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or not wanted.issubset(ids) or len(wanted) != len(gdb_ids):
        raise ValueError('入力checkpointのIDまたは要求IDが不正です。')
    chunk_size = manifest['chunk_size']
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('入力checkpointのchunk_sizeが不正です。')
    positions = {gid: i for i, gid in enumerate(ids)}
    chunks = sorted({positions[gid] // chunk_size for gid in gdb_ids})
    result = {}
    for chunk_id in chunks:
        path = folder / f'chunk_{chunk_id:06d}.json.gz'
        value = json.loads(gzip.decompress(path.read_bytes()))
        expected_ids = ids[chunk_id * chunk_size:(chunk_id + 1) * chunk_size]
        fields = {'schema', 'namespace', 'context_sha256', 'identity_sha256', 'chunk_id',
                  'expected_gdb_ids', 'gdb_ids', 'records', 'payload_sha256'}
        if set(value) != fields or _digest({k: v for k, v in value.items() if k != 'payload_sha256'}) != value['payload_sha256']:
            raise ValueError(f'入力chunk {chunk_id}の形式またはSHA256が一致しません。')
        if (value['schema'] != manifest['schema'] or value['namespace'] != 'inputs' or
                value['context_sha256'] != manifest['context_sha256'] or value['identity_sha256'] != manifest['identity_sha256'] or
                value['chunk_id'] != chunk_id or value['expected_gdb_ids'] != expected_ids):
            raise ValueError(f'入力chunk {chunk_id}の対象・contextが一致しません。')
        rows = value['records']
        if not isinstance(rows, list):
            raise ValueError('入力chunkのrecordsが不正です。')
        observed = []
        for row in rows:
            if set(row) != {'gdb_id', 'sha256', 'payload'} or not isinstance(row['payload'], dict) or _digest(row['payload']) != row['sha256']:
                raise ValueError('入力checkpointの個別記録SHA256が一致しません。')
            gid = row['gdb_id']; observed.append(gid)
            if gid in wanted:
                if gid in result:
                    raise ValueError('入力checkpointのIDが重複しています。')
                result[gid] = row['payload']
        if observed != expected_ids or value['gdb_ids'] != expected_ids:
            raise ValueError('全件合格済み入力checkpointに欠落・重複・順序違いがあります。')
    if set(result) != wanted:
        raise ValueError('必要な共通入力が揃っていません。')
    return result, {'manifest_sha256': _file_hash(manifest_path), 'identity_sha256': manifest['identity_sha256'],
                    'chunks_read': len(chunks), 'records_loaded': len(result)}


def _source_identity(ctx, cfg, selected_ids):
    from rdkit import rdBase
    import networkx
    return {
        'version': VERSION, 'stress_config': {k: v for k, v in cfg.items() if k != 'prediction_responses'},
        'selected_cohort_gdb_ids': selected_ids,
        'protocol_hash': ctx['summary']['protocol_hash'], 'schema_hash': ctx['schema']['schema_hash'],
        'dataset_hash': ctx['summary']['dataset_hash'], 'matrix_sha256': ctx['summary']['feature_matrix_sha256'],
        'targets_identity': ctx.get('manifest', {}),
        'fixed_sources': ctx['protocol']['sources'], 'stress_module_sha256': _file_hash(__file__),
        'input_kind': ctx.get('input_kind', 'native'),
        'input_adapter': ctx.get('manifest', {}).get('input_adapter'),
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                    'rdkit': rdBase.rdkitVersion, 'networkx': networkx.__version__},
        'cohort_policy': 'training_calibration_background; first_eligible_saved_training_IDs; fixed_cohort_per_curve',
        'torsion_level_definition': 'absolute_dihedral_degrees; original_QM9_reference_stored_separately',
        'response_definition': 'per_molecule_RMS_over_group_columns_of_shared_standardized_feature_difference',
    }


def _baseline_point(kind, level, input_hash, vocabulary, row_index):
    return {'kind': kind, 'level': float(level), 'status': 'checked', 'is_baseline': True, 'z_row': int(row_index),
            'audit': {'valid': True, 'baseline_reused_exactly': True, 'source_input_hash': input_hash,
                      'transformed_input_hash': input_hash, 'graph_held_fixed': True,
                      'charges_held_fixed': True, 'assignment_ensemble_held_fixed': True,
                      'cutoff_crossing_pairs': 0, 'cutoff_entering_pairs': 0, 'cutoff_leaving_pairs': 0,
                      'coordinate_rms_displacement_A': 0., 'atom_rms_displacement_A': 0.},
            'vocabulary': vocabulary}


def _compute_feature_record(ctx, gid, row, saved, cfg, identity_hash, stage):
    from gima3d_fixed.molecule import Molecule
    descriptor = ctx['descriptor']
    mol = Molecule.from_dict(saved['molecule'])
    if mol.gdb_id != gid or mol.input_hash != saved['molecule']['input_hash']:
        raise ValueError('保存入力の分子IDまたはinput hashが一致しません。')
    original_hash = mol.input_hash
    raw0 = np.asarray(ctx['raw_X'][row], dtype=np.float64)
    mean = np.asarray(descriptor.mean, dtype=np.float64); scale = np.asarray(descriptor.scale, dtype=np.float64)
    z0 = (raw0 - mean) / scale
    # この段階の対象構造だけ照合し、全10,000分子の再計算やfitはしない。
    baseline = descriptor.evaluate(mol)
    projected = descriptor.project(baseline.values)
    if not np.allclose(projected, raw0, rtol=1e-10, atol=1e-10):
        raise ValueError(f'GDB{gid}: 保存特徴行と保存入力からの射影が一致しません。')
    base_vocab = descriptor.vocabulary_diagnostics(baseline.values)
    local = mol.local_spec() if stage == 'local' else None
    torsion = mol.torsion_spec() if stage == 'torsion' else None
    cutoff = float(descriptor.basis['cutoff'])
    specs = {'noise': None, 'stretch': None if local is None else local['stretch'],
             'bend': None if local is None else local['bend'], 'torsion': torsion, 'mirror': None}
    level_sets = {'noise': cfg['noise_levels'], 'stretch': cfg['stretch_levels'],
                  'bend': cfg['bend_levels'], 'torsion': cfg['torsion_angles_deg'], 'mirror': [1.]}
    kinds = ('noise', 'stretch', 'bend') if stage == 'local' else (stage,)
    points, zs = [], []
    for kind in kinds:
        spec = specs[kind]; levels = level_sets[kind]; reason = None
        if kind in ('stretch', 'bend') and spec is None:
            reason = local.get('reason') or '対象となる局所変形経路がありません。'
        if kind == 'torsion' and spec is None:
            raise ValueError('採択済みtorsion親分子の経路が復元できません。')
        if kind == 'bend' and spec is not None and float(spec['original_angle_deg']) + max(levels) >= 179.999:
            reason = '指定グリッドに縮退する結合角が含まれます。'
        if reason:
            points.extend({'kind': kind, 'level': float(level), 'status': 'not_applicable', 'reason': reason} for level in levels)
            continue
        for level in levels:
            if kind in ('noise', 'stretch', 'bend') and level == 0.:
                points.append(_baseline_point(kind, level, original_hash, base_vocab, len(zs)))
                zs.append(z0.copy()); continue
            if kind == 'torsion':
                # 旧論文と同じ絶対角グリッド。0度も元構造ではなく指定角への回転。
                structures, audits = mol.torsion_scan(spec, [float(level)], cutoff=cutoff)
                changed, audit = structures[0], audits[0]
                audit['original_dihedral_deg'] = float(spec['original_dihedral_deg'])
                audit['angle_definition'] = 'absolute_dihedral_degrees'
            else:
                # 各分子では同じ方向を全noise強度で共有し、単調性を診断できる。
                noise_seed = int(np.random.SeedSequence([cfg['seed'], gid]).generate_state(1)[0])
                changed, audit = mol.deform(kind, level, spec, noise_seed, cutoff)
            if changed is None or not audit.get('valid', False):
                raise ValueError(f'GDB{gid} {kind} {level}: 変形に失敗しました: {audit.get("reason")}')
            if audit.get('source_input_hash') != original_hash or not all(audit.get(k) is True for k in ('graph_held_fixed', 'charges_held_fixed', 'assignment_ensemble_held_fixed')):
                raise ValueError('変形中に共通入力のグラフ・電荷・割当が固定されていません。')
            value = descriptor.evaluate(changed)
            transformed = descriptor.project(value.values, standardize=True)
            if transformed.shape != z0.shape or not np.isfinite(transformed).all():
                raise ValueError('stress特徴の形状または有限性が不正です。')
            points.append({'kind': kind, 'level': float(level), 'status': 'checked', 'is_baseline': False,
                           'z_row': len(zs), 'audit': audit, 'vocabulary': descriptor.vocabulary_diagnostics(value.values)})
            zs.append(transformed)
    if mol.input_hash != original_hash:
        raise ValueError('stress計算によって元の共通入力が変化しました。')
    values = np.asarray(zs, dtype=np.float64)
    meta = {'version': VERSION, 'stage': stage, 'context_sha256': identity_hash, 'gdb_id': int(gid),
            'input_hash': original_hash, 'n_columns': len(z0), 'points': points,
            'local_spec': local, 'torsion_spec': torsion,
            'baseline_raw_max_abs_difference': float(np.max(np.abs(projected - raw0), initial=0.)),
            'baseline_vocabulary': base_vocab}
    return values, meta


def _save_feature_record(folder, gid, values, meta):
    npz = folder / f'gdb_{gid:06d}.npz'; js = folder / f'gdb_{gid:06d}.json'
    temp = npz.with_name(npz.name + '.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f, standardized_values=values)
    temp.replace(npz)
    meta = {**meta, 'npz_sha256': _file_hash(npz)}
    meta['artifact_sha256'] = _digest(meta)
    _write_json(js, meta)
    return meta


def _load_feature_record(folder, gid, identity_hash, input_hash, n_columns):
    npz = folder / f'gdb_{gid:06d}.npz'; js = folder / f'gdb_{gid:06d}.json'
    if not js.exists():
        return None
    meta = json.loads(js.read_bytes())
    if _digest({k: v for k, v in meta.items() if k != 'artifact_sha256'}) != meta.get('artifact_sha256'):
        raise ValueError('保存stress記録のSHA256が一致しません。')
    if (meta['context_sha256'] != identity_hash or meta['gdb_id'] != gid or
            meta['input_hash'] != input_hash or meta['n_columns'] != n_columns):
        raise ValueError('保存stress記録の対象または定義が一致しません。')
    if not npz.is_file() or _file_hash(npz) != meta['npz_sha256']:
        raise ValueError('保存stress特徴配列のSHA256が一致しません。')
    with np.load(npz, allow_pickle=False) as archive:
        if archive.files != ['standardized_values']:
            raise ValueError('保存stress特徴配列のキーが一致しません。')
        values = archive['standardized_values']
    checked = [p for p in meta['points'] if p['status'] == 'checked']
    if values.shape != (len(checked), n_columns) or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError('保存stress特徴配列の形状・精度・有限性が不正です。')
    if [p['z_row'] for p in checked] != list(range(len(checked))):
        raise ValueError('保存stress特徴配列の行対応が一致しません。')
    return values, meta


def _stats(values):
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {'n': 0, 'mean': None, 'std': None, 'median': None, 'p05': None, 'p95': None, 'max': None}
    if not np.isfinite(a).all():
        raise ValueError('stress集計に非有限値があります。')
    return {'n': len(a), 'mean': float(a.mean()), 'std': float(a.std(ddof=0)),
            'median': float(np.median(a)), 'p05': float(np.quantile(a, .05)),
            'p95': float(np.quantile(a, .95)), 'max': float(a.max())}


def _select_cohorts(ctx, cfg, feature_root, expected_context):
    """訓練集合の固定順から採択。分子IDと不採択理由も保存して再利用する。"""
    from gima3d_fixed.molecule import Molecule
    from gima3d_fixed.geometry import select_chemical
    train_ids = [int(ctx['gdb_ids'][int(i)]) for i in ctx['splits']['train']]
    calibration = [int(gid) for gid in ctx['dataset']['calibration_ids']]
    if len(calibration) < cfg['n_background'] or not set(calibration).issubset(train_ids):
        raise ValueError('保存済み訓練較正集合に必要な背景分子がありません。')
    identity = {'source': _source_identity(ctx, cfg, []), 'train_ids': train_ids,
                'calibration_ids': calibration, 'expected_input_context': expected_context}
    identity_hash = _digest(identity)
    path = feature_root / 'cohort_selection.json'
    if path.exists():
        selection = json.loads(path.read_bytes())
        payload = {k: v for k, v in selection.items() if k != 'sha256'}
        if _digest(payload) != selection.get('sha256') or selection['identity_sha256'] != identity_hash:
            raise ValueError('保存済みstress分子集合の識別情報が一致しません。')
        wanted = sorted(set(gid for stage in ('local', 'torsion', 'mirror') for gid in selection['cohorts'][stage]))
        saved, input_audit = read_saved_inputs(ctx['input_dir'], wanted, expected_context,
                                              input_kind=ctx.get('input_kind', 'native'))
        return selection, saved, input_audit
    # 入力の復元のみ。特徴の再計算や結合の再推論は行わない。
    saved, input_audit = read_saved_inputs(ctx['input_dir'], train_ids, expected_context,
                                          input_kind=ctx.get('input_kind', 'native'))
    cohorts = {'background': calibration[:cfg['n_background']],
               'local': calibration[:cfg['n_local']], 'torsion': [], 'mirror': []}
    eligibility = []
    for scanned, gid in enumerate(train_ids, 1):
        need_t = len(cohorts['torsion']) < cfg['n_torsion']
        need_m = len(cohorts['mirror']) < cfg['n_mirror']
        if not need_t and not need_m:
            break
        mol = Molecule.from_dict(saved[gid]['molecule'])
        row = {'gdb_id': gid}
        if need_t:
            spec = mol.torsion_spec(); row['torsion_eligible'] = spec is not None
            if spec is not None:
                cohorts['torsion'].append(gid)
            else:
                row['torsion_reason'] = 'no_common_nondegenerate_separable_rotatable_path'
        if need_m:
            audits = [select_chemical(member, need_torsion=False, need_mirror=True) for member in mol.members]
            if any(a['rdkit_status'] != 'sanitized' for a in audits):
                raise ValueError(f'GDB{gid}: 保存入力の鏡映対象判定に失敗しました。')
            eligible = all(a['mirror_eligible'] for a in audits)
            row['mirror_eligible'] = eligible
            row['chiral_centers_by_assignment'] = [a['chiral_centers'] for a in audits]
            if eligible:
                cohorts['mirror'].append(gid)
            else:
                row['mirror_reason'] = 'no_assigned_stereocenter_in_every_saved_assignment'
        eligibility.append(row)
        if scanned % 200 == 0:
            print(f'stress対象選定 {scanned}/{len(train_ids)}、torsion {len(cohorts["torsion"])}/{cfg["n_torsion"]}、mirror {len(cohorts["mirror"])}/{cfg["n_mirror"]}', flush=True)
    for stage in ('torsion', 'mirror'):
        if len(cohorts[stage]) != cfg['n_' + stage]:
            _write_json(feature_root / 'insufficient_eligibility.json', {'stage': stage, 'requested': cfg['n_' + stage],
                        'available': len(cohorts[stage]), 'cohorts': cohorts, 'eligibility': eligibility})
            raise ValueError(f'{stage}の適用可能訓練分子が不足しています。要求{cfg["n_" + stage]}、取得{len(cohorts[stage])}。対象を自動変更せず停止しました。')
    selection = {'identity_sha256': identity_hash, 'cohorts': cohorts, 'eligibility': eligibility,
                 'n_scanned_training_molecules': len(eligibility),
                 'policy': 'local:first_training_calibration_IDs; torsion/mirror:first_eligible_training_IDs',
                 'cohort_difference_from_legacy': '公式除外を適用した固定10,000分子内の訓練集合を使用。旧先頭QM9分子集合とは一致しない。',
                 'mirror_rule': 'at_least_one_coordinate_assigned_stereocenter_in_every_saved_assignment'}
    selection['sha256'] = _digest(selection); _write_json(path, selection)
    wanted = set(gid for stage in ('local', 'torsion', 'mirror') for gid in cohorts[stage])
    return selection, {gid: saved[gid] for gid in wanted}, input_audit


def _spearman(x, y):
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def preflight_stress(ctx, run_dir, config):
    """高価な学習前に対象数と局所変形の実現性を確認する。記述子は評価しない。"""
    from gima3d_fixed.molecule import Molecule
    root = Path(run_dir) / 'stress'; root.mkdir(parents=True, exist_ok=True)
    cfg = _settings(config, len(ctx['splits']['train']))
    source = _source_identity(ctx, cfg, []); source_hash = _digest(source)
    feature_root = root / 'feature_cache' / source_hash[:20]; feature_root.mkdir(parents=True, exist_ok=True)
    _write_json(feature_root / 'identity.json', source)
    expected_context = {'protocol_hash': ctx['summary']['protocol_hash'], 'dataset_hash': ctx['summary']['dataset_hash'],
                        'mode': ctx['summary']['mode'], 'execution_ids': list(ctx['gdb_ids'])}
    try:
        selection, saved, input_audit = _select_cohorts(ctx, cfg, feature_root, expected_context)
        local_audit = []; counts = Counter(); n_geometry_checks = 0
        cutoff = float(ctx['descriptor'].basis['cutoff'])
        for gid in selection['cohorts']['local']:
            mol = Molecule.from_dict(saved[gid]['molecule']); local = mol.local_spec()
            seed = int(np.random.SeedSequence([cfg['seed'], gid]).generate_state(1)[0])
            for kind in ('noise', 'stretch', 'bend'):
                levels = cfg[kind + '_levels']; spec = None if kind == 'noise' else local[kind]
                reason = None
                if kind != 'noise' and spec is None:
                    reason = local.get('reason') or '対象となる局所変形経路がありません。'
                if kind == 'bend' and spec is not None and float(spec['original_angle_deg']) + max(levels) >= 179.999:
                    reason = '指定グリッドに縮退する結合角が含まれます。'
                if reason:
                    counts[(kind, 'not_applicable')] += 1
                    local_audit.append({'gdb_id': gid, 'kind': kind, 'status': 'not_applicable', 'reason': reason,
                                        'n_nonzero_geometry_checks': 0})
                    continue
                checked = 0
                for level in levels:
                    if level == 0.:
                        continue
                    changed, audit = mol.deform(kind, level, spec, seed, cutoff)
                    if changed is None or not audit.get('valid', False):
                        raise ValueError(f'GDB{gid} {kind} {level}: 学習前の局所変形確認に失敗しました: {audit.get("reason")}')
                    if audit.get('source_input_hash') != mol.input_hash or not all(audit.get(k) is True for k in ('graph_held_fixed', 'charges_held_fixed', 'assignment_ensemble_held_fixed')):
                        raise ValueError('学習前の変形で保存入力が固定されていません。')
                    checked += 1
                counts[(kind, 'applicable')] += 1; n_geometry_checks += checked
                local_audit.append({'gdb_id': gid, 'kind': kind, 'status': 'applicable', 'reason': '',
                                    'n_nonzero_geometry_checks': checked})
        result = {'status': 'passed', 'version': VERSION, 'feature_context_sha256': source_hash,
                  'cohort_selection_sha256': selection['sha256'], 'stress_config': cfg,
                  'cohorts': selection['cohorts'], 'n_scanned_training_molecules': selection['n_scanned_training_molecules'],
                  'local_applicable_counts': {kind: counts[(kind, 'applicable')] for kind in ('noise', 'stretch', 'bend')},
                  'local_not_applicable_counts': {kind: counts[(kind, 'not_applicable')] for kind in ('noise', 'stretch', 'bend')},
                  'local_geometry_audit': local_audit, 'n_local_geometry_checks': n_geometry_checks,
                  'n_descriptor_evaluations': 0, 'input_checkpoint_audit': input_audit,
                  'feature_cache_dir': str(feature_root.resolve()),
                  'note': '対象選定と局所変形だけを確認。局所変形の適用不能は分子を元の固定10,000件から除外する理由にはしない。'}
        _write_json(root / 'stress_preflight.json', result)
        print('stress学習前確認: 対象数と局所変形は合格。記述子の再計算は0件。', flush=True)
        return result
    except Exception as exc:
        _write_json(root / 'stress_preflight.json', {'status': 'failed', 'version': VERSION,
                    'feature_context_sha256': source_hash, 'reason': type(exc).__name__ + ': ' + str(exc)})
        raise


def _torsion_pair_metrics(gid, values, points, groups):
    checked = sorted((p for p in points if p['status'] == 'checked'), key=lambda p: p['level'])
    angles = np.asarray([p['level'] for p in checked], float)
    order = [p['z_row'] for p in checked]; z = values[order]
    left, right = np.triu_indices(len(z), 1)
    da = np.abs(angles[left] - angles[right]); da = np.minimum(da, 360. - da)
    eligible = da >= 30. - 1e-9
    rows = []
    for group, ind in groups.items():
        distances = np.sqrt(np.mean((z[left][:, ind] - z[right][:, ind]) ** 2, axis=1))
        amp = float(distances.max())
        rows.append({'gdb_id': gid, 'group': group, 'n_columns': len(ind), 'n_conformations': len(z),
                     'n_pairs': len(left), 'torsion_amplitude': amp,
                     'torsion_pairwise_spearman': _spearman(da, distances),
                     'torsion_responsive': int(amp > 1e-7),
                     'n_collision_eligible_pairs': int(eligible.sum()),
                     'n_collision_pairs': int(np.count_nonzero(eligible & (distances <= 1e-7)))})
    return rows


def _aggregate_responses(response_rows, prediction_rows, groups, target_names, target_units):
    bins = {}
    for p in response_rows:
        bins.setdefault((p['kind'], p['level'], p['group']), []).append(p['rms_standardized_response'])
    aggregate = [{'kind': k, 'level': level, 'group': group, 'n_columns': len(groups[group]), **_stats(values)}
                 for (k, level, group), values in sorted(bins.items())]
    bins = {}
    for p in prediction_rows:
        bins.setdefault((p['kind'], p['level'], p['target']), []).append(p)
    pred_aggregate = []
    for (k, level, target), values in sorted(bins.items()):
        j = target_names.index(target)
        pred_aggregate.append({'kind': k, 'level': level, 'target': target, 'unit': target_units[j],
                               'signed_shift_mean': float(np.mean([p['signed_prediction_shift'] for p in values])),
                               'normalized_absolute_shift_mean': float(np.mean([p['absolute_shift_over_training_std'] for p in values])),
                               **_stats([p['absolute_prediction_shift'] for p in values])})
    return aggregate, pred_aggregate


def _write_response_tables(out, response_rows, prediction_rows, diagnostic_rows, torsion_rows, groups, ctx):
    aggregate, pred_aggregate = _aggregate_responses(response_rows, prediction_rows, groups, list(ctx['target_names']), list(ctx['target_units']))
    _write_csv(out / 'descriptor_response_per_molecule.csv', response_rows,
               ['gdb_id', 'kind', 'level', 'group', 'n_columns', 'rms_standardized_response', 'rms_raw_response'])
    _write_csv(out / 'descriptor_response_summary.csv', aggregate,
               ['kind', 'level', 'group', 'n_columns', 'n', 'mean', 'std', 'median', 'p05', 'p95', 'max'])
    _write_csv(out / 'geometry_vocabulary_diagnostics.csv', diagnostic_rows,
               ['gdb_id', 'kind', 'level', 'status', 'reason', 'n_unseen_active', 'unseen_active_l1',
                'cutoff_crossing_pairs', 'min_pair_distance_A', 'near_collision_pairs_below_0p5_A'])
    _write_json(out / 'descriptor_response_summary.json', aggregate)
    if prediction_rows:
        _write_csv(out / 'prediction_response_per_molecule.csv', prediction_rows,
                   ['gdb_id', 'kind', 'level', 'target', 'unit', 'baseline_prediction', 'perturbed_prediction',
                    'signed_prediction_shift', 'absolute_prediction_shift', 'absolute_shift_over_training_std'])
        _write_csv(out / 'prediction_response_summary.csv', pred_aggregate,
                   ['kind', 'level', 'target', 'unit', 'signed_shift_mean', 'normalized_absolute_shift_mean',
                    'n', 'mean', 'std', 'median', 'p05', 'p95', 'max'])
        _write_json(out / 'prediction_response_summary.json', pred_aggregate)
    if torsion_rows:
        _write_csv(out / 'torsion_pairwise_per_parent.csv', torsion_rows,
                   ['gdb_id', 'group', 'n_columns', 'n_conformations', 'n_pairs', 'torsion_amplitude',
                    'torsion_pairwise_spearman', 'torsion_responsive', 'n_collision_eligible_pairs', 'n_collision_pairs'])
    # Table 2 / Figure 2用。torsionは元構造からの距離でなく、同一親分子の全配座対の最大距離。
    paper_rows = []
    for group, ind in groups.items():
        tr = [p for p in torsion_rows if p['group'] == group]
        mirror = [p['rms_standardized_response'] for p in response_rows if p['group'] == group and p['kind'] == 'mirror']
        row = {'group': group, 'n_columns': len(ind), 'n_torsion_parents': len(tr),
               'torsion_amplitude_median': float(np.median([p['torsion_amplitude'] for p in tr])) if tr else None,
               'torsion_responsive_fraction': float(np.mean([p['torsion_responsive'] for p in tr])) if tr else None,
               'n_mirror_parents': len(mirror), 'mirror_distance_median': float(np.median(mirror)) if mirror else None,
               'mirror_collision_rate': float(np.mean(np.asarray(mirror) <= 1e-7)) if mirror else None}
        rhos = [p['torsion_pairwise_spearman'] for p in tr if p['torsion_pairwise_spearman'] is not None]
        row['n_defined_torsion_correlations'] = len(rhos)
        row['torsion_pairwise_spearman_median'] = float(np.median(rhos)) if rhos else None
        denominator = sum(p['n_collision_eligible_pairs'] for p in tr)
        row['n_torsion_collision_eligible_pairs'] = denominator
        row['torsion_collision_rate'] = sum(p['n_collision_pairs'] for p in tr) / denominator if denominator else None
        for kind in ('noise', 'stretch', 'bend'):
            q = sorted([p for p in aggregate if p['group'] == group and p['kind'] == kind and p['level'] > 0], key=lambda p: p['level'])
            row[kind + '_n'] = q[-1]['n'] if q else 0
            row[kind + '_max_level'] = q[-1]['level'] if q else None
            row[kind + '_distance_median_at_max'] = q[-1]['median'] if q else None
            row[kind + '_distance_p95_at_max'] = q[-1]['p95'] if q else None
            row[kind + '_level_distance_spearman'] = _spearman([p['level'] for p in q], [p['median'] for p in q]) if q else None
        paper_rows.append(row)
    _write_csv(out / 'table2_figure2_nine_group_responses.csv', paper_rows, list(paper_rows[0]))
    _write_json(out / 'table2_figure2_nine_group_responses.json', paper_rows)
    return aggregate


def run_stress(ctx, run_dir, config, predictor=None):
    """旧論文の規模・強度を、検証済み2756列と訓練統計で再評価する。

    既定は学習器非依存。任意predictorは標準化済みfloat64全列を受け、
    元の単位の予測を返す。追加する場合だけprediction_responses=Trueとする。
    """
    run_dir = Path(run_dir); root = run_dir / 'stress'; root.mkdir(parents=True, exist_ok=True)
    cfg = _settings(config, len(ctx['splits']['train']))
    if not cfg['prediction_responses']:
        predictor = None
    elif predictor is None:
        raise ValueError('prediction_responses=Trueには学習済み予測器が必要です。')
    source = _source_identity(ctx, cfg, []); source_hash = _digest(source)
    feature_root = root / 'feature_cache' / source_hash[:20]; feature_root.mkdir(parents=True, exist_ok=True)
    _write_json(feature_root / 'identity.json', source)
    predictor_identity = None
    if predictor is not None:
        predictor_identity = config.get('predictor_identity', getattr(predictor, 'identity', None))
        if predictor_identity is None:
            raise ValueError('予測応答にはpredictor_identityが必要です。')
    analysis_identity = {'feature_context_sha256': source_hash, 'predictor_identity': predictor_identity,
                         'target_names': list(ctx['target_names']), 'target_units': list(ctx['target_units'])}
    analysis_hash = _digest(analysis_identity); out = root / 'responses' / analysis_hash[:20]
    out.mkdir(parents=True, exist_ok=True); _write_json(out / 'identity.json', analysis_identity)
    status_path = out / 'stress_summary.json'; started = time.monotonic(); active_gid = None; active_stage = 'selection'
    running = {'status': 'running', 'feature_context_sha256': source_hash, 'analysis_hash': analysis_hash,
               'prediction_responses': predictor is not None, 'stress_config': cfg}
    _write_json(status_path, running)
    _write_json(root / 'latest.json', {'result_dir': str(out.resolve()), 'analysis_hash': analysis_hash,
                                     'feature_context_sha256': source_hash})
    try:
        expected_context = {'protocol_hash': ctx['summary']['protocol_hash'], 'dataset_hash': ctx['summary']['dataset_hash'],
                            'mode': ctx['summary']['mode'], 'execution_ids': list(ctx['gdb_ids'])}
        selection, saved, input_audit = _select_cohorts(ctx, cfg, feature_root, expected_context)
        _write_json(out / 'cohort_selection.json', selection)
        cohorts = selection['cohorts']; by_id = {int(g): i for i, g in enumerate(ctx['gdb_ids'])}
        group_indices = {name: np.asarray(indices, dtype=int) for name, indices in ctx['groups'].items()}
        if len(group_indices) != 9 or any(len(v) == 0 for v in group_indices.values()):
            raise ValueError('stressには非空の9情報群が必要です。')
        groups = {'all': np.arange(len(ctx['schema']['names'])), **group_indices}
        responses, predictions_out, diagnostics, torsion_rows = [], [], [], []
        counts = Counter(); not_applicable = Counter(); eligible_ids = {kind: [] for kind in KINDS}
        n_resumed = 0; baseline_max_error = 0.; target_scale = np.asarray(ctx['y_scale'], float)
        mean, scale = np.asarray(ctx['descriptor'].mean), np.asarray(ctx['descriptor'].scale)
        completed = []
        for stage in ('local', 'torsion', 'mirror'):
            active_stage = stage; ids = cohorts[stage]
            stage_root = feature_root / stage; stage_root.mkdir(parents=True, exist_ok=True)
            stage_identity = _digest({'source_hash': source_hash, 'cohort_sha256': selection['sha256'], 'stage': stage})
            for count, gid in enumerate(ids, 1):
                active_gid = gid; row = by_id[gid]
                loaded = _load_feature_record(stage_root, gid, stage_identity, saved[gid]['molecule']['input_hash'], len(ctx['schema']['names']))
                if loaded is None:
                    values, meta = _compute_feature_record(ctx, gid, row, saved[gid], cfg, stage_identity, stage)
                    meta = _save_feature_record(stage_root, gid, values, meta)
                else:
                    values, meta = loaded; n_resumed += 1
                baseline_max_error = max(baseline_max_error, meta['baseline_raw_max_abs_difference'])
                z0 = (np.asarray(ctx['raw_X'][row], float) - mean) / scale
                if predictor is not None:
                    # 鏡映の補正式をfloat64で評価するため、ここではfloat32に丸めない。
                    batch = np.concatenate((z0[None, :], values), axis=0)
                    predicted = np.asarray(predictor(batch), dtype=np.float64)
                    if predicted.shape != (len(batch), len(ctx['target_names'])) or not np.isfinite(predicted).all():
                        raise ValueError('stress予測の出力形状または有限性が不正です。')
                    pred0 = predicted[0]; predictions = predicted[1:]
                for kind in sorted(set(p['kind'] for p in meta['points'])):
                    statuses = {p['status'] for p in meta['points'] if p['kind'] == kind}
                    if statuses == {'checked'}:
                        eligible_ids[kind].append(gid)
                    elif statuses != {'not_applicable'}:
                        raise ValueError('同じ曲線の途中で評価対象分子が変わっています。')
                if stage == 'torsion':
                    torsion_rows.extend(_torsion_pair_metrics(gid, values, meta['points'], groups))
                for p in meta['points']:
                    kind, level = p['kind'], p['level']; counts[(kind, level, p['status'])] += 1
                    if p['status'] != 'checked':
                        not_applicable[(kind, p['reason'])] += 1
                        diagnostics.append({'gdb_id': gid, 'kind': kind, 'level': level, 'status': p['status'],
                                            'reason': p['reason'], 'n_unseen_active': '', 'unseen_active_l1': '',
                                            'cutoff_crossing_pairs': '', 'min_pair_distance_A': '', 'near_collision_pairs_below_0p5_A': ''})
                        continue
                    z = values[p['z_row']]
                    if p.get('is_baseline') and not np.array_equal(z, z0):
                        raise ValueError('変位0のstress特徴が保存済み基準特徴と一致しません。')
                    delta = z - z0; raw_delta = delta * scale
                    for group, ind in groups.items():
                        responses.append({'gdb_id': gid, 'kind': kind, 'level': level, 'group': group,
                                          'n_columns': len(ind), 'rms_standardized_response': float(np.sqrt(np.mean(delta[ind] ** 2))),
                                          'rms_raw_response': float(np.sqrt(np.mean(raw_delta[ind] ** 2)))})
                    if predictor is not None:
                        dp = predictions[p['z_row']] - pred0
                        if p.get('is_baseline') and not np.allclose(dp, 0., rtol=0., atol=1e-6 * target_scale):
                            raise ValueError('予測器の0変位応答が0と一致しません。')
                        for j, target in enumerate(ctx['target_names']):
                            predictions_out.append({'gdb_id': gid, 'kind': kind, 'level': level, 'target': target,
                                'unit': ctx['target_units'][j], 'baseline_prediction': float(pred0[j]),
                                'perturbed_prediction': float(predictions[p['z_row'], j]), 'signed_prediction_shift': float(dp[j]),
                                'absolute_prediction_shift': float(abs(dp[j])), 'absolute_shift_over_training_std': float(abs(dp[j]) / target_scale[j])})
                    audit, vocab = p['audit'], p['vocabulary']
                    diagnostics.append({'gdb_id': gid, 'kind': kind, 'level': level, 'status': 'checked', 'reason': '',
                        'n_unseen_active': vocab['n_unseen_active'], 'unseen_active_l1': vocab['unseen_active_l1'],
                        'cutoff_crossing_pairs': audit.get('cutoff_crossing_pairs', 0), 'min_pair_distance_A': audit.get('min_pair_distance_A', ''),
                        'near_collision_pairs_below_0p5_A': audit.get('near_collision_pairs_below_0p5_A', 0)})
                if count % 10 == 0 or count == len(ids):
                    print(f'stress {stage} {count}/{len(ids)}、保存済み再利用累計 {n_resumed}', flush=True)
            completed.append(stage)
            _write_response_tables(out, responses, predictions_out, diagnostics, torsion_rows, groups, ctx)
            _write_json(status_path, {**running, 'completed_stages': completed, 'n_resumed_feature_records': n_resumed,
                                      'elapsed_seconds': time.monotonic() - started})
        _write_json(out / 'eligible_ids_by_kind.json', eligible_ids)
        summary = {'status': 'passed', 'version': VERSION, 'analysis_hash': analysis_hash,
                   'feature_context_sha256': source_hash, 'source_schema_hash': ctx['schema']['schema_hash'],
                   'stress_config': cfg, 'prediction_responses': predictor is not None,
                   'n_expected': sum(len(cohorts[k]) for k in ('local', 'torsion', 'mirror')),
                   'n_validated': sum(len(cohorts[k]) for k in ('local', 'torsion', 'mirror')),
                   'n_unique_parent_molecules': len(set(cohorts['local'] + cohorts['torsion'] + cohorts['mirror'])),
                   'cohorts': cohorts, 'completed_stages': completed, 'n_resumed_feature_records': n_resumed,
                   'input_checkpoint_audit': input_audit, 'n_applicable_by_kind': {kind: len(v) for kind, v in eligible_ids.items()},
                   'baseline_raw_max_abs_difference': baseline_max_error,
                   'not_applicable_point_counts': [{'kind': k, 'reason': reason, 'n_points': n} for (k, reason), n in sorted(not_applicable.items())],
                   'counts': [{'kind': k, 'level': level, 'status': status, 'n': n} for (k, level, status), n in sorted(counts.items())],
                   'elapsed_seconds': time.monotonic() - started, 'result_dir': str(out.resolve()), 'feature_cache_dir': str(feature_root.resolve()),
                   'invariance': '前段の固定10,000分子検証で完了済み。今回の段階では再計算しない。',
                   'interpretation': '学習器非依存の固定記述子応答。任意の予測応答も変形後DFT正解値を用いず、予測精度・MAEではない。',
                   'cohort_policy': selection['policy'], 'legacy_cohort_difference': selection['cohort_difference_from_legacy'],
                   'legacy_scaler_difference': '旧背景集合由来の尺度は使わず、予測に使う訓練標準偏差と固定2756列を全stressで共用。',
                   'noise_direction_policy': '各分子のseedをseed42とGDB IDから固定し、全強度で同じ方向を共有。旧コードの強度別独立noiseとは異なる。',
                   'torsion_definition': '絶対角−180〜165度（既定15度間隔）。振幅は同一親分子の全配座対RMS距離の最大値。',
                   'continuity_limit': '有限グリッドの応答・順位相関。全域連続性・単調性・物理妥当性の証明ではない。',
                   'raw_rms_limit': 'raw RMSは単位の異なる特徴を含むため群間比較に用いず、標準化RMSを主結果とする。'}
        _write_json(status_path, summary); _write_json(root / 'stress_summary.json', summary)
        return summary
    except Exception as exc:
        failed = {'status': 'failed', 'version': VERSION, 'analysis_hash': analysis_hash,
                  'feature_context_sha256': source_hash, 'stage': active_stage, 'gdb_id': active_gid,
                  'reason': type(exc).__name__ + ': ' + str(exc), 'elapsed_seconds': time.monotonic() - started}
        _write_json(status_path, failed); _write_json(root / 'stress_summary.json', failed)
        raise
