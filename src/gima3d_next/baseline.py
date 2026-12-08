"""同じ確定分子集合上の任意実行SOAP/MBTR比較。既定の検証からは呼ばない。

数値設定は既存論文のstress notebookで明示された値。旧checkpointの
837/2891列を流用せず、今回の訓練集合だけで定数列除外と標準化を行う。
"""
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import json
import numpy as np

from .core import digest, sha_file, write_json, read_json

VERSION = 'GIMA3D_optional_baselines_v1'
SPECIES = ['H', 'C', 'N', 'O', 'F']
SOAP_SETTINGS = dict(species=SPECIES, periodic=False, r_cut=4.5, n_max=4,
                     l_max=3, sigma=.3, average='inner', sparse=False, dtype='float32')
MBTR_COMMON = dict(species=SPECIES, periodic=False,
                   weighting={'function': 'exp', 'scale': .5, 'threshold': 1e-3},
                   normalization='n_atoms', sparse=False, dtype='float32')
MBTR2_SETTINGS = dict(MBTR_COMMON, geometry={'function': 'inverse_distance'},
                     grid={'min': 0., 'max': 2., 'n': 60, 'sigma': .05})
MBTR3_SETTINGS = dict(MBTR_COMMON, geometry={'function': 'cosine'},
                     grid={'min': -1., 'max': 1., 'n': 40, 'sigma': .08})


def saved_input_context(ctx):
    return {'protocol_hash': ctx['summary']['protocol_hash'],
            'dataset_hash': ctx['summary']['dataset_hash'],
            'mode': ctx['summary']['mode'], 'execution_ids': list(ctx['gdb_ids'])}


def read_molecule_records(ctx, gdb_ids=None):
    """署名・行順を確認した保存入力。結合再推定や記述子再計算は行わない。"""
    from .stress import read_saved_inputs
    ids = list(ctx['gdb_ids'] if gdb_ids is None else gdb_ids)
    return read_saved_inputs(ctx['input_dir'], ids, saved_input_context(ctx),
                             input_kind=ctx.get('input_kind', 'native'))


def read_atomic_counts(ctx):
    """U0原子参照補正用の H/C/N/O/F 数。全分子グラフを再構築しない。

    Returns counts[N,5], audit; 行順はctx['gdb_ids']、列順はSPECIES。
    """
    records, audit = read_molecule_records(ctx)
    rows = []
    for gid in ctx['gdb_ids']:
        record = records[gid]
        # record_hashは公開QM9原レコードの指紋であり、この保存payloadの
        # 自己ハッシュではない。payloadはread_saved_inputsで照合済み。
        molecule = record['molecule']
        if molecule['gdb_id'] != gid:
            raise ValueError('保存分子ID不一致')
        elements = molecule['elements']; xyz = np.asarray(molecule['xyz'], dtype=float)
        if not elements or not set(elements).issubset(SPECIES) or xyz.shape != (len(elements), 3) or not np.isfinite(xyz).all():
            raise ValueError('保存元素または座標の形式が不正です。')
        counts = Counter(elements); rows.append([counts[e] for e in SPECIES])
    result = np.asarray(rows, dtype=np.int64)
    return result, {**audit, 'species': SPECIES, 'gdb_ids': list(ctx['gdb_ids']),
                    'counts_sha256': digest(result.tolist()),
                    'graph_reconstruction': False, 'descriptor_recalculation': False}


def _engines():
    from dscribe.descriptors import SOAP, MBTR
    installed = {'dscribe': version('dscribe'), 'ase': version('ase')}
    if installed != {'dscribe': '2.1.2', 'ase': '3.25.0'}:
        raise ValueError('任意比較には dscribe==2.1.2 と ase==3.25.0 が必要です。')
    return SOAP(**SOAP_SETTINGS), MBTR(**MBTR2_SETTINGS), MBTR(**MBTR3_SETTINGS), installed


def _atomic_savez(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _validate_numeric(x, expected_rows):
    if x.ndim != 2 or len(x) != expected_rows or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('比較記述子の形状または有限性が不正です。')


def _fit_matrix(raw, names, groups, training_rows):
    """訓練集合のみで分散閾値1e-12を適用し、同じ訓練統計で標準化。"""
    raw = np.asarray(raw, dtype=np.float64)
    train = raw[np.asarray(training_rows, dtype=int)]
    mean = train.mean(axis=0); variance = train.var(axis=0, ddof=0)
    keep = np.flatnonzero(np.isfinite(variance) & (variance > 1e-12))
    if not len(keep):
        raise ValueError('訓練分散を持つ比較列がありません。')
    scale = np.sqrt(variance[keep]); selected = raw[:, keep]
    z = (selected - mean[keep]) / scale
    group_array = np.asarray(groups, dtype=str)[keep]
    schema = {'names': np.asarray(names, dtype=str)[keep].tolist(),
              'raw_column_indices': keep.tolist(), 'mean': mean[keep].tolist(),
              'scale': scale.tolist(),
              'groups': {g: np.flatnonzero(group_array == g).tolist() for g in dict.fromkeys(groups)
                         if np.any(group_array == g)},
              'raw_n_features': int(raw.shape[1]), 'n_features': int(len(keep)),
              'selection': 'training_variance_gt_1e-12', 'standardization': 'training_mean_std_ddof0'}
    return selected, z, schema


def generate_baselines(ctx, output_dir, methods=('SOAP', 'MBTR'), chunk_size=100):
    """任意の外部比較行列を生成して永続保存する。元GIMA行列には触れない。

    計算は明示的に呼んだ場合のみ。中断時には完成チャンクを再利用する。
    戻り値には各記述子の独立したcontextが入り、同じ学習APIに渡せる。
    """
    if not methods or len(set(methods)) != len(methods) or any(m not in ('SOAP', 'MBTR') for m in methods):
        raise ValueError('methodsはSOAP/MBTRの重複なしの指定が必要です。')
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('chunk_sizeは正整数です。')
    from ase import Atoms
    soap, mbtr2, mbtr3, installed = _engines()
    ids = list(ctx['gdb_ids'])
    records, audit = read_molecule_records(ctx)
    identity = {'version': VERSION, 'source': saved_input_context(ctx),
                'source_input_audit': audit,
                'source_payloads_sha256': digest([records[gid] for gid in ids]),
                'methods': list(methods), 'chunk_size': chunk_size,
                'settings': {'SOAP': SOAP_SETTINGS, 'MBTR2': MBTR2_SETTINGS, 'MBTR3': MBTR3_SETTINGS},
                'software': {**installed, 'numpy': np.__version__},
                'module_sha256': sha_file(__file__), 'train_rows': ctx['splits']['train'].tolist()}
    identity_hash = digest(identity)
    root = Path(output_dir) / 'optional_baselines' / identity_hash[:20]
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'identity.json').exists() and read_json(root / 'identity.json') != identity:
        raise ValueError('比較記述子の保存定義が一致しません。')
    write_json(root / 'identity.json', identity)
    parts = {m: [] for m in methods}
    for start in range(0, len(ids), chunk_size):
        chunk_ids = ids[start:start + chunk_size]
        file = root / 'chunks' / f'{start // chunk_size:06d}.npz'
        receipt = file.with_suffix('.json')
        if file.exists() and receipt.exists():
            saved = read_json(receipt)
            if saved != {'identity_sha256': identity_hash, 'gdb_ids': chunk_ids, 'sha256': sha_file(file)}:
                raise ValueError('比較記述子のチャンク識別情報が違います。')
            with np.load(file, allow_pickle=False) as z:
                if set(z.files) != set(methods) | {'gdb_ids'} or z['gdb_ids'].tolist() != chunk_ids:
                    raise ValueError('比較記述子のチャンク行順が違います。')
                arrays = {m: z[m].copy() for m in methods}
        else:
            systems = []
            for gid in chunk_ids:
                molecule = records[gid]['molecule']
                if molecule['gdb_id'] != gid:
                    raise ValueError('比較記述子入力の分子IDが違います。')
                xyz = np.asarray(molecule['xyz'], dtype=float)
                if xyz.shape != (len(molecule['elements']), 3) or not np.isfinite(xyz).all():
                    raise ValueError('比較記述子入力の座標が不正です。')
                systems.append(Atoms(symbols=molecule['elements'], positions=xyz, pbc=False))
            arrays = {}
            if 'SOAP' in methods:
                arrays['SOAP'] = np.asarray(soap.create(systems, n_jobs=1), dtype=np.float32)
            if 'MBTR' in methods:
                arrays['MBTR'] = np.hstack((np.asarray(mbtr2.create(systems, n_jobs=1), dtype=np.float32),
                                             np.asarray(mbtr3.create(systems, n_jobs=1), dtype=np.float32)))
            for x in arrays.values():
                _validate_numeric(x, len(chunk_ids))
            _atomic_savez(file, gdb_ids=np.asarray(chunk_ids, dtype=np.int64), **arrays)
            write_json(receipt, {'identity_sha256': identity_hash, 'gdb_ids': chunk_ids, 'sha256': sha_file(file)})
        for m, x in arrays.items():
            _validate_numeric(x, len(chunk_ids)); parts[m].append(x)
        print(f'任意比較記述子 {min(start + chunk_size, len(ids))}/{len(ids)}', flush=True)
    result = {}
    for method in methods:
        raw = np.concatenate(parts[method], axis=0)
        if method == 'SOAP':
            names = [f'SOAP::{i}' for i in range(raw.shape[1])]; groups = ['soap'] * raw.shape[1]
        else:
            n2 = mbtr2.get_number_of_features(); n3 = mbtr3.get_number_of_features()
            if raw.shape[1] != n2 + n3:
                raise ValueError('MBTRの二体・三体列数が一致しません。')
            names = [f'MBTR2::{i}' for i in range(n2)] + [f'MBTR3::{i}' for i in range(n3)]
            groups = ['mbtr_2body'] * n2 + ['mbtr_3body'] * n3
        selected, z, schema = _fit_matrix(raw, names, groups, ctx['splits']['train'])
        schema.update(method=method, identity_sha256=identity_hash,
                      source_gdb_ids=ids, training_gdb_ids=[ids[int(i)] for i in ctx['splits']['train']],
                      mirror_policy='all_even', historical_dimension_not_forced=True)
        schema['schema_sha256'] = digest(schema)
        _atomic_savez(root / f'{method}.npz', raw_X=selected, X=z, gdb_ids=np.asarray(ids, dtype=np.int64))
        write_json(root / f'{method}_schema.json', schema)
        current = dict(ctx)
        current.update(X=z, raw_X=selected, mean=np.asarray(schema['mean']), scale=np.asarray(schema['scale']),
                       mirror_signs=np.ones(z.shape[1]), mirror_offset=np.zeros(z.shape[1]), groups=schema['groups'])
        current['manifest'] = {**ctx['manifest'], 'representation': method, 'n_features': z.shape[1],
                               'descriptor_identity': identity_hash, 'descriptor_schema': schema['schema_sha256'],
                               'reflection_policy': 'all_features_reflection_even'}
        result[method] = current
    write_json(root / 'summary.json', {'status': 'passed', 'methods': {m: int(v['X'].shape[1]) for m, v in result.items()},
                                      'n_molecules': len(ids), 'identity_sha256': identity_hash,
                                      'scope': 'optional_SOAP_MBTR_matrices_only; no_other_paper_comparators',
                                      'no_original_GIMA_recalculation': True})
    return result
