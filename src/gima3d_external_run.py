"""固定 QM9 10,000 分子に対する比較記述子の独立・再開可能な計算。

元の GIMA 実装・保存特徴・実行中の学習には書き込まない。
一つの method を同時に複数ランタイムで実行しないこと。
"""
from __future__ import annotations

import argparse
import copy
from importlib.metadata import version
import json
from pathlib import Path
import platform
import traceback

import numpy as np

from gima3d_next import core, train
from gima3d_next.baseline import read_molecule_records, _fit_matrix
from gima3d_next.run import target_context
from gima3d_parallel import role_lock, require, under

VERSION = 'GIMA3D_external_comparators_v1.1.0'
METHODS = ('SOAP', 'MBTR', 'HDAD', 'MBDF', 'RDKit-All', 'RDKit-FP+2D')
TARGETS = ['mu', 'alpha', 'gap', 'U0', 'Cv']
CHUNK_SIZE = 100


def _engine(method):
    from gima3d_external_features import Engine
    require(method in METHODS, '比較記述子名が不正です。')
    return Engine(method)


def _source_hashes():
    import gima3d_parallel
    root = Path(__file__).resolve().parent
    names = ['gima3d_external_run.py', 'gima3d_external_features.py', 'gima3d_mbdf.py']
    names += [str(p.relative_to(root)) for p in sorted((root/'vendor').rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc')]
    for name in ('gima3d_hdad.py', 'gima3d_rdkit.py'):
        if (root/name).is_file(): names.append(name)
    hashes = {name: core.sha_file(root/name) for name in names}
    hashes['gima3d_parallel.py'] = core.sha_file(gima3d_parallel.__file__)
    return hashes


def _paper_config(config, synthetic=False):
    cfg = train._configuration(config)
    require(config.get('targets') == TARGETS, '対象は論文の5物性に固定します。')
    if not synthetic:
        fixed = train._configuration(core.read_json(Path(core.__file__).parent.parent / 'paper_config.json'))
        a, b = copy.deepcopy(cfg), copy.deepcopy(fixed)
        a.pop('device'); b.pop('device')
        require(a == b, '学習条件が現在の論文用 GIMA 設定と一致しません。')
    return cfg


def target_config(config, target):
    require(target in TARGETS, '物性名が不正です。')
    cfg = copy.deepcopy(train._configuration(config))
    if target != 'mu':
        cfg['models'] = ['residual_block']
    return cfg


def _environment():
    from rdkit import rdBase
    values = {'python': platform.python_version(), 'numpy': np.__version__,
              'rdkit': rdBase.rdkitVersion}
    for package in ('dscribe', 'ase', 'numba', 'scipy'):
        values[package] = version(package)
    return values


def _gima_contract(ctx):
    # Mount path is not chemistry. All identifiers, scalers and transforms are.
    return {k: v for k, v in ctx['manifest'].items() if k != 'input_dir'}


def _validate_schema(schema):
    names, groups = schema['names'], schema['groups']
    signs = np.asarray(schema['parity'], dtype=np.float64)
    require(len(names) > 0 and len(set(names)) == len(names), '比較記述子の列名が空または重複しています。')
    require(len(groups) == len(names) and all(isinstance(g, str) and g for g in groups), '比較記述子の群が不正です。')
    require(signs.shape == (len(names),) and np.isin(signs, [-1., 1.]).all(), '比較記述子の鏡映規則が不正です。')
    for indices in schema.get('stages', {}).values():
        require(indices and len(set(indices)) == len(indices) and all(type(i) is int and 0 <= i < len(names) for i in indices),
                '階層に含まれる列の指定が不正です。')


def _make_identity(ctx, config, method, engine, synthetic=False):
    cfg = _paper_config(config, synthetic=synthetic)
    # GPU/CPU capabilities are bound by each target's training identity. The
    # configured device policy remains exact; feature creation itself uses CPU.
    schema = engine.schema(); _validate_schema(schema)
    engine_identity = engine.identity()
    require(json.loads(json.dumps(schema, allow_nan=False)) == schema
            and json.loads(json.dumps(engine_identity, allow_nan=False)) == engine_identity,
            '比較記述子の定義にJSON保存前後で変化する型があります。')
    scientific = core.run_identity(config)
    from gima3d_parallel import compatible_software
    software_contract = compatible_software(scientific['software']) if not synthetic else {'synthetic':True}
    return {'version': VERSION, 'method': method, 'synthetic': bool(synthetic),
            'gima_contract': _gima_contract(ctx), 'configuration': cfg,
            'engine': engine_identity, 'engine_schema': schema,
            'feature_environment': _environment(), 'addon_sources': _source_hashes(),
            'training_software_contract':software_contract,
            'source_hashes': scientific['source_hashes'], 'chunk_size': CHUNK_SIZE,
            'gdb_ids': list(ctx['gdb_ids']),
            'splits_by_gdb_id': {k: [ctx['gdb_ids'][int(i)] for i in ctx['splits'][k]] for k in ('train', 'valid', 'test')},
            'fit_scope': 'mu:3families_x5seeds; alpha/gap/U0/Cv:block_x5seeds',
            'test_used_for_feature_fit_or_model_selection': False}


def _lock_json(path, value):
    path = Path(path)
    if path.is_file():
        require(core.read_json(path) == value, '保存済みの定義と一致しません: ' + str(path))
    else:
        core.write_json(path, value)


def _prepare(ctx, output_root, config, method, synthetic=False):
    engine = _engine(method)
    identity = _make_identity(ctx, config, method, engine, synthetic=synthetic)
    ih = core.digest(identity)
    method_root = Path(output_root) / method
    root = method_root / ih[:20]
    root.mkdir(parents=True, exist_ok=True)
    _lock_json(root / 'run_identity.json', identity)
    _lock_json(root / 'gima_input_receipt.json', ctx['manifest'])
    _lock_json(root / 'paper_config.json', config)
    core.write_json(method_root / 'latest_external.json', {'run_hash': ih, 'run_dir': str(root.resolve()), 'method': method})
    return root, identity, engine


def _array(row, width):
    row = np.asarray(row, np.float64)
    require(row.shape == (width,) and np.isfinite(row).all(), '記述子の列数または有限性が不正です。')
    return row


def numeric_tolerance(engine, width):
    """原法の丸めがある列だけに許容幅を付け、値そのものは変更しない。"""
    fallback = {'rtol': 1e-6,
                'atol': 1.1e-5 if getattr(engine, 'method', '') in ('SOAP', 'MBTR') else 1e-7,
                'reason': '既存実装の浮動小数点許容幅'}
    spec = engine.numeric_tolerance() if hasattr(engine, 'numeric_tolerance') else fallback
    rtol = float(spec['rtol']); atol = np.asarray(spec['atol'], dtype=np.float64)
    if atol.ndim == 0: atol = np.full(width, float(atol), dtype=np.float64)
    require(atol.shape == (width,) and np.isfinite(atol).all() and (atol >= 0).all()
            and np.isfinite(rtol) and 0 <= rtol <= 1e-5, '不変性の数値許容幅が不正です。')
    metadata = {'rtol': rtol, 'atol_by_column': atol.tolist(), 'reason': str(spec['reason'])}
    return rtol, atol, metadata


def preflight(ctx, root, identity, engine):
    ids = [ctx['gdb_ids'][int(i)] for i in ctx['splits']['train'][:32]]
    records, audit = read_molecule_records(ctx, ids)
    schema = identity['engine_schema']; width = len(schema['names'])
    rng = np.random.default_rng(918)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rot) < 0: rot[:, 0] *= -1
    signs = np.asarray(schema['parity'])
    rtol, atol, tolerance = numeric_tolerance(engine, width)
    checks = []
    for gid in ids:
        from gima3d_fixed.molecule import Molecule
        rec = records[gid]
        xyz = np.asarray(rec['molecule']['xyz'], np.float64)
        base = _array(engine.describe(rec), width)
        moved = _array(engine.describe(rec, coords=xyz @ rot + [2.1, -1.3, .7]), width)
        mirrored = xyz.copy(); mirrored[:, 0] *= -1
        mirror = _array(engine.describe(rec, coords=mirrored), width)
        molecule = Molecule.from_dict(rec['molecule'])
        permuted = _array(engine.describe(molecule.permuted(rng.permutation(len(xyz)).astype(int))),width)
        require(np.allclose(base, moved, rtol=rtol, atol=atol), f'回転・並進チェックが一致しません: GDB {gid}')
        require(np.allclose(base * signs, mirror, rtol=rtol, atol=atol), f'鏡映規則が一致しません: GDB {gid}')
        require(np.allclose(base,permuted,rtol=rtol,atol=atol), f'原子順序の入替チェックが一致しません: GDB {gid}')
        checks.append({'gdb_id': gid, 'rotation_translation_max_abs': float(np.max(np.abs(base-moved))),
                       'reflection_max_abs': float(np.max(np.abs(base*signs-mirror))),
                       'atom_permutation_max_abs':float(np.max(np.abs(base-permuted)))})
    # Before the 10,000-molecule feature job, exercise the actual device and
    # paper architecture once at the unfiltered (upper-bound) input width.
    from gima3d_next.runtime_check import check_runtime
    smoke = dict(ctx)
    smoke.update(X=np.zeros((16,width),np.float64),Y=np.zeros((16,1),np.float32),
                 groups={g:[i for i,v in enumerate(schema['groups']) if v==g] for g in dict.fromkeys(schema['groups'])},
                 mirror_signs=signs,mirror_offset=np.zeros(width,np.float64))
    runtime_check = check_runtime(smoke,root/'preflight_runtime',identity['configuration'])
    result = {'status': 'passed', 'run_hash': core.digest(identity), 'n_checked': len(ids),
              'synthetic':identity.get('synthetic',False),
              'raw_n_features': width, 'input_audit': audit, 'checks': checks,
              'numeric_tolerance': tolerance,
              'runtime_check':runtime_check,
              'scope': 'descriptor checks on fixed training IDs; no accuracy result or trained model'}
    core.write_json(root / 'preflight.json', result)
    print(f'{identity["method"]}: 固定訓練分子 {len(ids)} 件の記述子・回転・鏡映を確認しました。', flush=True)
    return result


def _fit_schema(raw, engine_schema, ctx, identity):
    selected, z, schema = _fit_matrix(raw, engine_schema['names'], engine_schema['groups'], ctx['splits']['train'])
    keep = schema['raw_column_indices']
    schema.update(method=identity['method'], engine_schema=engine_schema,
                  parity=np.asarray(engine_schema['parity'], int)[keep].tolist(),
                  gdb_ids=list(ctx['gdb_ids']),
                  training_gdb_ids=[ctx['gdb_ids'][int(i)] for i in ctx['splits']['train']],
                  run_hash=core.digest(identity), no_target_values_used=True,
                  old_descriptor_dimension_not_forced=True)
    schema['schema_sha256'] = core.digest(schema)
    return selected, z, schema


def _feature_context(ctx, raw, selected, z, schema, identity):
    current = dict(ctx)
    mean, scale = np.asarray(schema['mean']), np.asarray(schema['scale'])
    signs = np.asarray(schema['parity'], np.float64)
    current.update(raw_full_X=raw, raw_X=selected, X=z, mean=mean, scale=scale,
                   mirror_signs=signs, mirror_offset=(signs-1)*mean/scale,
                   groups=schema['groups'], external_schema=schema)
    current['manifest'] = {**ctx['manifest'], 'representation': identity['method'],
        'n_features': len(schema['names']), 'group_counts': {g: len(c) for g, c in schema['groups'].items()},
        'descriptor_identity': core.digest(identity), 'descriptor_schema': schema['schema_sha256'],
        'reflection_policy': 'same_scalar_average_of_original_and_affine_reflected_descriptor',
        'feature_fit': 'fixed_specification; constant_filter_and_scaler_training8000_only'}
    train._checked_context(current)
    return current


def generate_features(ctx, root, identity, engine):
    require((root / 'preflight.json').is_file() and core.read_json(root/'preflight.json').get('status') == 'passed'
            and core.read_json(root/'preflight.json').get('run_hash') == core.digest(identity),
            '同じ定義で短い事前検証を完了してください。')
    if (root / 'features/completed.json').is_file():
        return _load_features_at(ctx, root)[1]
    ids = list(ctx['gdb_ids']); records, audit = read_molecule_records(ctx)
    schema = identity['engine_schema']; width = len(schema['names'])
    fdir = root / 'features'; fdir.mkdir(parents=True, exist_ok=True)
    feature_identity = {'run_hash': core.digest(identity), 'source_payloads_sha256': core.digest([records[g] for g in ids]),
                        'source_audit': audit, 'engine_schema': schema, 'gdb_ids': ids}
    _lock_json(fdir / 'identity.json', feature_identity)
    fh = core.digest(feature_identity)
    raw = np.empty((len(ids), width), dtype=np.float64)
    for start in range(0, len(ids), CHUNK_SIZE):
        chunk_ids = ids[start:start+CHUNK_SIZE]
        path = fdir / 'chunks' / f'{start//CHUNK_SIZE:06d}.npz'
        receipt = path.with_suffix('.json')
        if path.is_file() and receipt.is_file():
            require(core.read_json(receipt) == {'feature_identity_sha256': fh, 'gdb_ids': chunk_ids, 'sha256': core.sha_file(path)},
                    '保存記述子チャンクが破損または別条件です。')
            with np.load(path, allow_pickle=False) as data:
                require(set(data.files) == {'values', 'gdb_ids'} and data['gdb_ids'].tolist() == chunk_ids, '記述子チャンクの行順が違います。')
                values = np.asarray(data['values'], np.float64)
        else:
            values = np.stack([_array(engine.describe(records[g]), width) for g in chunk_ids])
            train._write_npz(path, values=values, gdb_ids=np.asarray(chunk_ids, np.int64))
            core.write_json(receipt, {'feature_identity_sha256': fh, 'gdb_ids': chunk_ids, 'sha256': core.sha_file(path)})
        require(values.shape == (len(chunk_ids), width) and np.isfinite(values).all(), '保存記述子の形状が違います。')
        raw[start:start+len(chunk_ids)] = values
        print(f'{identity["method"]}: 記述子 {start+len(chunk_ids)}/{len(ids)}', flush=True)
    selected, z, fitted = _fit_schema(raw, schema, ctx, identity)
    require(np.isfinite(raw).all() and np.isfinite(selected).all() and np.isfinite(z).all(),
            '全分子の特徴または訓練集合だけによる前処理に非有限値があります。学習へ進みません。')
    train._write_npz(fdir / 'matrix.npz', raw_full_X=raw, raw_X=selected, X=z, gdb_ids=np.asarray(ids, np.int64))
    core.write_json(fdir / 'schema.json', fitted)
    current = _feature_context(ctx, raw, selected, z, fitted, identity)
    _lock_json(root / 'input_receipt.json', current['manifest'])
    seal = {'status': 'passed', 'run_hash': core.digest(identity), 'feature_identity_sha256': fh,
            'schema_sha256': fitted['schema_sha256'], 'n_molecules': len(ids), 'n_features': z.shape[1],
            'population_validation': {'gdb_ids_sha256': core.digest(ids), 'n_expected': len(ctx['gdb_ids']),
                'n_checked': len(ids), 'all_raw_and_scaled_values_finite': True,
                'all_rows_have_same_schema': True, 'no_molecule_removed': True,
                'training_started': False},
            'artifacts': {n: core.sha_file(fdir/n) for n in ('identity.json', 'schema.json', 'matrix.npz')},
            'input_receipt_sha256': core.sha_file(root/'input_receipt.json')}
    core.write_json(fdir / 'completed.json', seal)
    return current


def _check_identity(identity, ctx=None):
    require(identity.get('version') == VERSION and identity.get('method') in METHODS, '比較計算の実行定義が不正です。')
    require(identity.get('addon_sources') == _source_hashes(), '比較計算コードが保存時と一致しません。')
    actual = core.run_identity({'targets': TARGETS})['source_hashes']
    require(identity.get('source_hashes') == actual, '共通の記述子・学習実装が一致しません。')
    engine = _engine(identity['method'])
    require(identity['engine'] == engine.identity() and identity['engine_schema'] == engine.schema(), '比較記述子の設定・列・依存ライブラリが一致しません。')
    synthetic = identity.get('synthetic', False)
    cfg = dict(identity['configuration'], targets=TARGETS)
    _paper_config(cfg, synthetic=synthetic)
    if not synthetic:
        from gima3d_parallel import compatible_software
        require(identity['training_software_contract'] == compatible_software(core.runtime_identity()), '比較学習の固定ライブラリ版が一致しません。')
        source_kind = identity['gima_contract'].get('input_kind', 'native')
        source_contract = core.expected_input_identity({'input_kind': source_kind})
        require(identity['gima_contract']['source'] == source_contract and identity['gima_contract']['targets_sha256'] == core.EXPECTED_TARGETS_HASH,
                '比較に使った前段の固定入力が異なります。')
        require(len(identity['gdb_ids']) == 10000, '固定10,000分子ではありません。')
    if ctx is not None:
        from gima3d_parallel import scientific_receipt
        require(scientific_receipt(identity['gima_contract']) == scientific_receipt(_gima_contract(ctx)),
                '現在の GIMA 入力と比較計算の入力が一致しません。')
        require(identity['gdb_ids'] == list(ctx['gdb_ids']), '分子の行順が違います。')
        require(identity['splits_by_gdb_id'] == {k: [ctx['gdb_ids'][int(i)] for i in ctx['splits'][k]] for k in ('train','valid','test')},
                '訓練・検証・テスト分割が違います。')


def _load_features_at(ctx, root):
    root = Path(root)
    identity = core.read_json(root/'run_identity.json'); _check_identity(identity, ctx)
    seal = core.read_json(root/'features/completed.json')
    require(seal.get('status') == 'passed' and seal['run_hash'] == core.digest(identity), '比較記述子の計算が完了していません。')
    require(seal.get('population_validation') == {'gdb_ids_sha256': core.digest(list(ctx['gdb_ids'])),
                'n_expected': len(ctx['gdb_ids']), 'n_checked': len(ctx['gdb_ids']),
                'all_raw_and_scaled_values_finite': True, 'all_rows_have_same_schema': True,
                'no_molecule_removed': True, 'training_started': False},
            '固定分子全体の特徴検査が未完了です。学習へ進みません。')
    require(set(seal['artifacts']) == {'identity.json','schema.json','matrix.npz'}, '比較特徴のハッシュ一覧が不完全です。')
    for name, value in seal['artifacts'].items():
        require(core.sha_file(under(root/'features', name)) == value, '比較記述子ファイルのハッシュ不一致: '+name)
    require(core.sha_file(root/'input_receipt.json') == seal['input_receipt_sha256'], '比較入力 receipt が一致しません。')
    fi = core.read_json(root/'features/identity.json')
    require(core.digest(fi) == seal['feature_identity_sha256'] and fi['run_hash'] == core.digest(identity), '特徴計算の署名が一致しません。')
    schema = core.read_json(root/'features/schema.json')
    ss = dict(schema); sh = ss.pop('schema_sha256')
    require(sh == core.digest(ss) == seal['schema_sha256'], '列定義のハッシュが一致しません。')
    require(schema['engine_schema'] == identity['engine_schema'], '比較記述子の生列定義が一致しません。')
    with np.load(root/'features/matrix.npz', allow_pickle=False) as data:
        require(set(data.files) == {'raw_full_X','raw_X','X','gdb_ids'} and data['gdb_ids'].tolist() == list(ctx['gdb_ids']), '比較記述子行列の行順が違います。')
        raw, selected, z = (np.asarray(data[n], np.float64) for n in ('raw_full_X','raw_X','X'))
    require(raw.shape == (len(ctx['gdb_ids']), len(identity['engine_schema']['names'])) and np.isfinite(raw).all(), '生特徴行列が不正です。')
    expected_raw, expected_z, expected_schema = _fit_schema(raw, identity['engine_schema'], ctx, identity)
    require(expected_schema == schema and np.array_equal(selected, expected_raw) and np.array_equal(z, expected_z),
            '特徴選択・訓練集合のみの標準化が再計算と一致しません。')
    current = _feature_context(ctx, raw, selected, z, schema, identity)
    from gima3d_parallel import scientific_receipt
    require(scientific_receipt(core.read_json(root/'input_receipt.json')) == scientific_receipt(current['manifest']),
            '比較記述子の入力条件が違います。')
    return raw, current, schema, root


def discover_method(external_root, method, require_features=False):
    require(method in METHODS, '比較記述子名が不正です。')
    base = Path(external_root)/method
    if not base.is_dir(): raise FileNotFoundError('比較記述子の結果がありません: '+str(base))
    marker = 'features/completed.json' if require_features else 'external_completed.json'
    matches = [p.parent if marker == 'external_completed.json' else p.parent.parent for p in base.glob('*/'+marker)]
    if not matches: raise FileNotFoundError(f'{method}: 必要な完了結果がまだありません: {base}')
    require(len(matches) == 1, f'{method}: 完了候補が {len(matches)} 件です。条件の異なる結果を自動選択しません。')
    return matches[0]


def load_complete_features(ctx, external_root, method):
    return _load_features_at(ctx, discover_method(external_root, method, require_features=True))


def _same_numbers(a, b, label):
    if a is None or b is None:
        require(a is b, label+'が一致しません。')
    else:
        require(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-10), label+'が一致しません。')


def _verify_target(root, identity, receipt, target, ctx, verify_weights):
    cfg = target_config(identity['configuration'], target)
    base = root/'targets'/target/'training'
    tid = core.read_json(base/'identity.json'); summary = core.read_json(base/'summary.json')
    selection = core.read_json(base/'selection.json'); eh = core.digest(tid)
    from gima3d_parallel import _target_receipt, _completed
    require(tid.get('configuration') == cfg and summary.get('configuration') == cfg, '学習器設定が一致しません。')
    require(summary.get('status') == 'passed' and summary.get('experiment_hash') == eh and selection.get('experiment_hash') == eh,
            '比較モデルが完了していません: '+target)
    require(tid.get('input') == summary.get('input_manifest') == _target_receipt(receipt,target), '単一物性の入力定義が一致しません。')
    require(tid.get('sources') == {n: identity['source_hashes']['gima3d_next/'+n] for n in ('train.py','models.py')}, '学習コードが一致しません。')
    require(summary.get('test_used_for_selection') is False and selection.get('test_used_for_selection') is False and tid.get('test_used_for_selection') is False,
            'テスト集合での選択は禁止です。')
    require(tid.get('runtime') == summary.get('runtime'), '学習環境の記録が違います。')
    if not identity.get('synthetic'):
        versions = tid['runtime']['versions']; expected_software = identity['training_software_contract']
        for key in ('numpy','torch') + (('xgboost',) if 'xgboost' in cfg['models'] else ()):
            value = str(versions.get(key,'')).split('+',1)[0] if key == 'torch' else versions.get(key)
            require(value == expected_software[key], '学習時の '+key+' 版が論文設定と違います。')
    rows = summary.get('models', [])
    require(len(rows) == len(cfg['models']) and {r['family'] for r in rows} == set(cfg['models']), '比較モデルが不足・重複しています。')
    require(summary.get('n_features') == receipt['n_features'] and summary.get('n_targets') == 1, '入出力の次元が違います。')
    j = receipt['target_names'].index(target); unit = receipt['target_units'][j]
    scoring_ctx = {'target_names':[target], 'target_units':[unit]}
    out, aggregates, score_map = [], [], {}
    for row in rows:
        family = row['family']; seeds = cfg['seeds']
        require(row.get('seeds') == seeds and row.get('n_seeds') == len(seeds), '学習seedが不足・重複しています。')
        path = under(base,row['predictions_file'])
        with np.load(path,allow_pickle=False) as data:
            require(data['target_names'].tolist() == [target] and data['target_units'].tolist() == [unit], '物性・単位が違います。')
            targets = {}; valid_seed = []
            for split in ('valid','test'):
                require(data[split+'_gdb_ids'].tolist() == identity['splits_by_gdb_id'][split], '保存予測の分子IDまたは順序が違います。')
                y = np.asarray(data[split+'_target'],np.float64); pred = np.asarray(data[split+'_prediction'],np.float64)
                require(y.shape == pred.shape == (len(identity['splits_by_gdb_id'][split]),1) and np.isfinite(y).all() and np.isfinite(pred).all(), '保存予測に非有限値または次元不一致があります。')
                if ctx is not None:
                    require(np.array_equal(y,np.asarray(ctx['y'])[ctx['splits'][split],j:j+1]), '保存された正解値が固定 QM9 と一致しません。')
                targets[split] = y
            preds = np.asarray(data['seed_test_predictions'],np.float64)
            require(preds.shape == (len(seeds),len(targets['test']),1) and np.isfinite(preds).all(), 'seed別予測が不正です。')
            require(np.allclose(preds.mean(axis=0),data['test_prediction'],rtol=1e-7,atol=1e-7), 'seed平均と保存アンサンブルが違います。')
            for k,seed in enumerate(seeds):
                d = base/family/f'seed_{seed}'
                _completed(d,eh,family,seed,cfg,receipt['n_features'],verify_weights)
                done = core.read_json(d/'completed.json')
                require(done['identity']['column_indices'] == list(range(receipt['n_features'])), '学習に使用した列が一致しません。')
                with np.load(d/'valid_prediction.npz',allow_pickle=False) as vp:
                    v = np.asarray(vp['prediction'],np.float64)
                require(v.shape == targets['valid'].shape and np.isfinite(v).all(), '検証予測が不正です。')
                valid_seed.append(v)
                m = train._metrics(scoring_ctx,targets['test'],preds[k])[0]
                for name in ('mae','rmse','r2'): _same_numbers(m[name],row['seed_test_metrics'][k][0][name], 'テスト '+name)
                out.append({'descriptor': identity['method'], 'display_name': identity['engine'].get('display_name',identity['method']),
                            'family':family,'seed':seed,**m,'n_features':receipt['n_features'],
                            'n_parameters':done.get('metadata',{}).get('n_parameters')})
            expected_valid = np.mean(valid_seed,axis=0)*receipt['y_scale'][j]+receipt['y_mean'][j]
            require(np.allclose(expected_valid,data['valid_prediction'],rtol=1e-7,atol=1e-7), '検証予測と保存モデルの検証出力が違います。')
            normalized_y = ((targets['valid']-receipt['y_mean'][j])/receipt['y_scale'][j]).astype(np.float32)
            score_map[family] = float(np.mean((normalized_y-np.mean(valid_seed,axis=0))**2))
        sr = {'descriptor':identity['method'],'display_name':identity['engine'].get('display_name',identity['method']),
              'target':target,'unit':unit,'family':family,'n_seeds':len(seeds),'n_features':receipt['n_features']}
        current = out[-len(seeds):]
        for metric in ('mae','rmse','r2'):
            vals = [r[metric] for r in current]
            sr[metric+'_mean'] = float(np.mean(vals)) if all(x is not None for x in vals) else None
            sr[metric+'_sd'] = float(np.std(vals,ddof=1)) if len(vals)>1 and all(x is not None for x in vals) else None
            _same_numbers(sr[metric+'_mean'],row['seed_metric_summary']['test'][0][metric+'_mean'], '集計 '+metric)
            _same_numbers(sr[metric+'_sd'],row['seed_metric_summary']['test'][0][metric+'_sd'], '集計標準偏差 '+metric)
        aggregates.append(sr)
    chosen = min(cfg['models'],key=lambda f:(score_map[f],cfg['models'].index(f)))
    require(selection['selected_family'] == summary['selected_family'] == chosen, '検証だけから再現したモデル選択が違います。')
    for family,value in score_map.items(): _same_numbers(value,selection['valid_nmse_by_family'][family], 'モデル選択スコア')
    return out, aggregates


def _sealed_files(root):
    files = [root/n for n in ('run_identity.json','gima_input_receipt.json','input_receipt.json','paper_config.json','preflight.json','features/completed.json')]
    files += sorted((root/'targets').rglob('*'))
    return {str(p.relative_to(root)):core.sha_file(p) for p in files if p.is_file() and not p.name.endswith('.partial')}


def verify_method(run_dir, ctx=None, verify_weights=True, require_seal=True):
    root = Path(run_dir); identity = core.read_json(root/'run_identity.json')
    _check_identity(identity,ctx)
    receipt = core.read_json(root/'input_receipt.json')
    if ctx is not None:
        _load_features_at(ctx,root)
    else:
        seal = core.read_json(root/'features/completed.json')
        require(seal['status'] == 'passed' and seal['run_hash'] == core.digest(identity), '記述子計算が未完了です。')
        for name,value in seal['artifacts'].items(): require(core.sha_file(under(root/'features',name)) == value,'記述子ハッシュ不一致')
    metrics, summaries = [], []
    for target in TARGETS:
        rows, agg = _verify_target(root,identity,receipt,target,ctx,verify_weights)
        metrics += rows; summaries += agg
    n = len(identity['configuration']['seeds'])*7
    require(len(metrics) == n and (identity.get('synthetic') or n == 35), '必須の学習結果数が一致しません。')
    result = {'status':'passed','version':VERSION,'method':identity['method'],'identity_hash':core.digest(identity),
              'fit_count':len(metrics),'metrics':metrics,'summaries':summaries,
              'frozen_targets_rechecked':ctx is not None,'run_dir':str(root.resolve()),'synthetic':identity.get('synthetic',False)}
    if require_seal:
        seal = core.read_json(root/'external_completed.json')
        require(seal.get('status') == 'passed' and seal['identity_hash'] == core.digest(identity) and seal['fit_count'] == n,
                '比較計算の完了記録が一致しません。')
        for name,value in seal['artifacts'].items():
            require(core.sha_file(under(root,name)) == value,'比較計算の結果が変更されています: '+name)
        require(seal['metrics'] == metrics and seal['summaries'] == summaries, '完了記録と再集計した予測指標が違います。')
    return result


def train_method(ctx, root, identity, config):
    if (root/'external_completed.json').is_file():
        print('検証済みの完了学習を再利用します。',flush=True)
        return verify_method(root,ctx=ctx)
    raw, current, schema, _ = _load_features_at(ctx,root)
    from gima3d_next.runtime_check import check_runtime
    check_runtime(current,root,config)
    for target in TARGETS:
        cfg = target_config(config,target)
        print(f'{identity["method"]}: {target} / {len(cfg["models"])} 学習器 / {len(cfg["seeds"])} seed',flush=True)
        train.run_training(target_context(current,target),root/'targets'/target,cfg)
    result = verify_method(root,ctx=ctx,require_seal=False)
    result['artifacts'] = _sealed_files(root)
    core.write_json(root/'external_completed.json',result)
    train._write_csv(root/'external_seed_metrics.csv',result['metrics'])
    train._write_csv(root/'external_summary.csv',result['summaries'])
    return result


def execute(stage, method, input_dir, output_root, local_root, config, recover_lock_token=None):
    _paper_config(config)
    require(stage in ('preflight','features','train','verify'),'実行段階が不正です。')
    ctx = core.load_context(input_dir,local_root,config)
    if stage == 'verify':
        result = verify_method(discover_method(output_root,method),ctx=ctx)
        print(json.dumps({k:result[k] for k in ('status','method','fit_count','run_dir')},ensure_ascii=False),flush=True)
        return result
    with role_lock(Path(output_root)/method,recover_lock_token or None):
        root,identity,engine = _prepare(ctx,output_root,config,method)
        marker = root/'stages'/f'{stage}.json'
        core.write_json(marker,{'status':'running','stage':stage,'run_hash':core.digest(identity)})
        try:
            if stage == 'preflight': result = preflight(ctx,root,identity,engine)
            elif stage == 'features': result = {'status':'passed','n_features':generate_features(ctx,root,identity,engine)['X'].shape[1]}
            else: result = train_method(ctx,root,identity,config)
            core.write_json(marker,{'status':'passed','stage':stage,'run_hash':core.digest(identity)})
            print('保存先:',root,flush=True)
            return result
        except BaseException as exc:
            core.write_json(marker,{'status':'failed','stage':stage,'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()})
            raise


def main():
    p=argparse.ArgumentParser(description='固定 QM9 比較記述子の検証・特徴生成・35学習')
    p.add_argument('--stage',required=True,choices=['preflight','features','train','verify'])
    p.add_argument('--method',required=True,choices=METHODS)
    for name in ('input-dir','output-root','local-root','config'): p.add_argument('--'+name,required=True)
    p.add_argument('--recover-lock-token',default='')
    a=p.parse_args()
    execute(a.stage,a.method,a.input_dir,a.output_root,a.local_root,core.read_json(a.config),a.recover_lock_token)


if __name__ == '__main__': main()
