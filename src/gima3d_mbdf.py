"""著者公開 MBDF 6成分版の固定容量ラッパー。

論文本文の5成分版と区別する。公開コードの積分・座標換算・並べ替えは
変更しない。公開APIが入力データから決める元素別bag容量は、QM9の
事前定義上限に置き換える。全データ正規化は無効にし、別の共通学習処理で
訓練集合のみの列選択と標準化を行う。教師値は受け取らない。
"""
from __future__ import annotations

import hashlib
import importlib.util
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

VERSION = 'GIMA3D_MBDF_author_six_functionals_fixed_capacity_v1_1'
DISPLAY_NAME = 'MBDF (author implementation, six functionals)'
COMMIT = '6258ac9d68a033d055ec0efcdebc68537c12df5c'
SOURCE_SHA256 = 'c36b0305c6ba0a8ff1d74a228eab1d6b34c1ad3d934f3d5515edbb5935f38542'
LICENSE_SHA256 = 'aa9bcce6d2624bbfc62985a8bd6cfc5ad5d7e806aedef84e3db659dc7b3c9015'
ELEMENTS = ('H', 'C', 'N', 'O', 'F')
ATOMIC_NUMBERS = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}
CAPACITY = {'H': 20, 'C': 9, 'N': 9, 'O': 9, 'F': 9}
FUNCTIONALS = ('F2_0a', 'F2_0b', 'F2_1', 'F2_2', 'F3_0', 'F3_1')
SETTINGS = {'step_r': 0.1, 'cutoff_r': 8.0, 'step_a': 0.02,
            'angular_scaling': 4.0, 'normalized': False, 'local': False}
_UPSTREAM = None
_GRIDS = None


def _upstream():
    global _UPSTREAM, _GRIDS
    if _UPSTREAM is None:
        root = Path(__file__).resolve().parent / 'vendor'
        for name, expected in (('MBDF.py', SOURCE_SHA256), ('LICENSE', LICENSE_SHA256)):
            actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError('公式 MBDF の同梱ソースまたはライセンスが一致しません: ' + name)
        module_name = '_gima3d_official_mbdf_' + COMMIT[:12]
        spec = importlib.util.spec_from_file_location(module_name, root / 'MBDF.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        _UPSTREAM = module
        _GRIDS = module.fourier_grid()
    return _UPSTREAM


def identity():
    return {
        'version': VERSION, 'repository': 'https://github.com/dkhan42/MBDF',
        'display_name': DISPLAY_NAME,
        'commit': COMMIT, 'source_sha256': SOURCE_SHA256,
        'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'license': 'MIT', 'license_sha256': LICENSE_SHA256,
        'settings': dict(SETTINGS), 'element_capacity': dict(CAPACITY),
        'fixed_length': '56 element-specific atom slots x 6 functionals = 336 raw columns',
        'bag_order': 'ascending atomic number; each functional descending; zero padding at end of each element bag',
        'flatten_order': 'F (functional-major)', 'capacity_fit_on_dataset': False,
        'normalization_fit_on_dataset': False,
        'coordinates': 'QM9 DFT Angstrom; official a2b=1.88973 conversion',
        'quadrature_convention': 'published generate_mbdf argument handling unchanged, including radial step and unit conversion',
        'upstream_modified': False,
        'paper_five_functional_equivalence_claimed': False,
        'author_global_representation': 'six functionals, element-wise per-functional sorting; not Density of Functionals',
        'deviations_from_author_public_api': [
            'predeclared element capacities instead of maxima over the input dataset',
            'normalized=False; shared downstream standardization fitted on training rows only'],
        'differences_from_paper_description': [
            'author published code uses four two-body and two three-body channels, not five channels',
            'published-code coefficients and cutoff8_A retained',
            'published-code independent component sorting, not row-norm atom sorting'],
        'upstream_diatomic_branch': 'preserved exactly, including its two-body array convention',
        'software': {name: version(name) for name in ('numpy', 'numba', 'joblib')},
    }


def schema():
    slots = [(e, rank) for e in ELEMENTS for rank in range(CAPACITY[e])]
    names = [f'MBDF|{f}|Z={ATOMIC_NUMBERS[e]}|rank={rank:02d}'
             for f in FUNCTIONALS for e, rank in slots]
    groups = ['mbdf_2body' if i < 4 else 'mbdf_3body'
              for i in range(6) for _ in slots]
    size = len(slots)
    stages = {name: list(range(k * size)) for name, k in (
        ('MBDF-S1-2B0', 2), ('MBDF-S2-2B1', 3), ('MBDF-S3-2B2', 4),
        ('MBDF-S4-3B0', 5), ('MBDF-S5-Full', 6))}
    return {'names': names, 'groups': groups, 'parity': [1] * len(names),
            'stages': stages, 'n_features': len(names),
            'display_name': DISPLAY_NAME}


def describe(elements, xyz):
    """一分子の公式global MBDFを返す。入力座標・原子順を書き換えない。"""
    elements = tuple(str(e) for e in elements)
    coordinates = np.asarray(xyz, dtype=np.float64)
    if (coordinates.shape != (len(elements), 3) or not np.isfinite(coordinates).all()
            or len(elements) < 2 or not set(elements).issubset(ATOMIC_NUMBERS)):
        raise ValueError('MBDF の元素・座標が不正です（単原子は公式実装の対象外）。')
    if len(elements) > 29 or sum(e != 'H' for e in elements) > 9:
        raise ValueError('MBDF 入力は QM9 の原子数上限を超えています。')
    for e, capacity in CAPACITY.items():
        if elements.count(e) > capacity:
            raise ValueError('MBDF の固定元素容量を超えました: ' + e)
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    distance2 = np.sum(differences * differences, axis=-1)
    distance2[np.diag_indices_from(distance2)] = np.inf
    if np.min(distance2) <= 1e-16:
        raise ValueError('MBDF 入力に重なった原子があります。')
    upstream = _upstream()
    charges = np.asarray([ATOMIC_NUMBERS[e] for e in elements], dtype=np.float64)
    keys = np.asarray([ATOMIC_NUMBERS[e] for e in ELEMENTS], dtype=np.float64)
    asize = {float(ATOMIC_NUMBERS[e]): capacity for e, capacity in CAPACITY.items()}
    step_r = SETTINGS['step_r']
    cutoff_r = SETTINGS['cutoff_r']
    array = upstream.mbdf_global(
        charges, coordinates * upstream.a2b, asize, sum(CAPACITY.values()), keys,
        _GRIDS[0], _GRIDS[1], int(cutoff_r / step_r) + 1,
        int(np.pi / SETTINGS['step_a']) + 1, step_r,
        cutoff_r * upstream.a2b, SETTINGS['angular_scaling'])
    result = np.asarray(array, dtype=np.float64).ravel(order='F')
    if result.shape != (336,) or not np.isfinite(result).all():
        raise ValueError('公式 MBDF の出力形状または有限性が不正です。')
    return result
