"""原著の幾何・公開binを踏襲したHDAD-adapted。

著者の計算済みベクトルを完全再現した実装ではない。二面角の分類は
公開READMEの W-X-Y と W-X-Z という面の定義を文字通りに採用する。
未収録の元素組合せ、同距離近傍、直線構造の規約を明示して補う。
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import hashlib
import json
import math

import numpy as np

VERSION = 'GIMA3D_HDAD_adapted_1.0.0'
DISPLAY_NAME = 'HDAD-adapted'
ROOT = Path(__file__).resolve().parent
BIN_ROOT = ROOT / 'vendor' / 'hdad_faber2017'
# 公開ファイルの元素対順に合わせる。原子indexの大小では並べない。
SPECIES = ('C', 'F', 'N', 'O', 'H')
ELEMENT_RANK = {symbol: i for i, symbol in enumerate(SPECIES)}
FALLBACK_ANGLE_KNOTS = 19
NEIGHBOR_TIE_ATOL_ANGSTROM = 1e-10
NEIGHBOR_TIE_RTOL = 1e-10
PLANE_SINE_TOLERANCE = 1e-10
ZERO_DISTANCE_ANGSTROM = 1e-12
NUMERIC_ATOL = 1e-7
NUMERIC_RTOL = 1e-7


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pair(a, b):
    return tuple(sorted((a, b), key=ELEMENT_RANK.__getitem__))


@lru_cache(maxsize=1)
def _definition():
    """全元素辞書から固定した列を作る。データや正解値にはfitしない。"""
    records, blocks, names, groups, extensions, repeated = [], {}, [], [], [], []
    pairs = tuple(combinations_with_replacement(SPECIES, 2))
    keys = [('dist',) + pair for pair in pairs]
    keys += [('ang', center) + pair for center in SPECIES for pair in pairs]
    keys += [('dihed', center, axis) + pair
             for center, axis in product(SPECIES, repeat=2) for pair in pairs]
    all_files = sorted(BIN_ROOT.glob('category-bins-*'))
    if len(all_files) != 186:
        raise ValueError('著者公開HDAD binファイル186件が必要です。')
    for key in keys:
        name = 'category-bins-' + '-'.join(key)
        path = BIN_ROOT / name
        if path.is_file():
            original = np.loadtxt(path, dtype=np.float64, ndmin=1)
            if original.ndim != 1 or not len(original) or not np.isfinite(original).all() or np.any(np.diff(original) < 0):
                raise ValueError('著者binの形式が不正です: ' + name)
            knots = np.unique(original)
            if len(knots) != len(original):
                repeated.append({'category': '-'.join(key), 'original_count': len(original),
                                 'unique_count': len(knots)})
            origin = 'author_nonuniform_knots'
        else:
            if key[0] == 'dist':
                raise ValueError('距離binが不足しています: ' + name)
            knots = np.linspace(0., math.pi, FALLBACK_ANGLE_KNOTS)
            origin = 'study_extension_19_uniform_knots_0_to_pi'
            extensions.append('-'.join(key))
        start = len(names)
        blocks[key] = (start, knots)
        family = {'dist': 'distance', 'ang': 'angle', 'dihed': 'torsion'}[key[0]]
        names.extend('HDAD-adapted|' + '|'.join(key) + '|knot=' + format(float(k), '.17g') for k in knots)
        groups.extend([family] * len(knots))
        records.append({'category': '-'.join(key), 'origin': origin,
                        'n_knots': len(knots), 'start': start})
    stages = {'HD': [i for i, g in enumerate(groups) if g == 'distance'],
              'HDA': [i for i, g in enumerate(groups) if g in ('distance', 'angle')],
              'HDAD': list(range(len(names)))}
    if len(set(names)) != len(names):
        raise ValueError('HDAD列名が重複しています。')
    files = {p.name: _sha(p) for p in all_files}
    return {'blocks': blocks, 'names': names, 'groups': groups, 'stages': stages,
            'category_records': records, 'extensions': extensions,
            'duplicate_knots_collapsed': repeated, 'author_file_sha256': files}


def schema():
    definition = _definition()
    return {'method': 'HDAD', 'display_name': DISPLAY_NAME,
            'names': list(definition['names']), 'groups': list(definition['groups']),
            'parity': [1] * len(definition['names']),
            'stages': {k: list(v) for k, v in definition['stages'].items()},
            'raw_n_features': len(definition['names'])}


def identity():
    definition = _definition()
    return {'version': VERSION, 'display_name': DISPLAY_NAME,
            'module_sha256': _sha(__file__), 'species_order': list(SPECIES),
            'geometry': {'distance': 'all_unordered_atom_pairs',
                         'angle': 'all_unordered_pairs_among_3_nearest_neighbors_of_each_center',
                         'dihedral': 'axis_neighbor_and_unordered_other_neighbor_pair_among_4_nearest_neighbors',
                         'plane_definition': 'normals cross(X-W,Y-W) and cross(X-W,Z-W)',
                         'angle_definition': 'atan2(norm(cross(normal1,normal2)),dot(normal1,normal2)); unsigned [0,pi]',
                         'chemical_label': 'ordered_center_W_axis_X_then_element_sorted_outer_pair_Y_Z'},
            'histogram': {'interpolation': 'linear_to_two_bracketing_knots',
                          'outside_grid': 'saturate_to_endpoint', 'aggregation': 'sum',
                          'existing_grids': 'author_public_nonuniform_bin_locations',
                          'unpublished_category_grid': '19 uniform knots from 0 to pi, inclusive',
                          'duplicate_author_knots': 'exact duplicates collapsed; no finite-width interval changed'},
            'neighbor_ties': {'policy': 'average uniformly over all fixed-size neighbor subsets at cutoff tie',
                              'absolute_tolerance_angstrom': NEIGHBOR_TIE_ATOL_ANGSTROM,
                              'relative_tolerance': NEIGHBOR_TIE_RTOL,
                              'evaluation': 'analytic subset inclusion probabilities, no atom-index tiebreak'},
            'linear_planes': {'policy': 'omit contribution when either plane is undefined',
                              'sine_threshold': PLANE_SINE_TOLERANCE,
                              'extra_molecules_excluded': False},
            'zero_distance_angstrom': ZERO_DISTANCE_ANGSTROM,
            'numeric_tolerance': {'atol': NUMERIC_ATOL, 'rtol': NUMERIC_RTOL},
            'categories': definition['category_records'],
            'extended_categories': list(definition['extensions']),
            'duplicate_knots_collapsed': definition['duplicate_knots_collapsed'],
            'author_file_sha256': dict(definition['author_file_sha256']),
            'author_data_complete_vector_reproduction': False,
            'fitting': 'none; downstream train-only variance selection and scaling'}


def _neighborhood(distances, center, count):
    """同距離境界の全候補と、固定近傍/境界近傍の分類を返す。"""
    possible = np.flatnonzero(np.arange(len(distances)) != center)
    k = min(count, len(possible))
    if k == 0:
        return [], set(), 0, 0
    boundary = float(np.partition(distances[possible], k - 1)[k - 1])
    tolerance = NEIGHBOR_TIE_ATOL_ANGSTROM + NEIGHBOR_TIE_RTOL * abs(boundary)
    strict = possible[distances[possible] < boundary - tolerance]
    tied = possible[np.abs(distances[possible] - boundary) <= tolerance]
    slots = k - len(strict)
    if not (0 < slots <= len(tied)):
        raise ValueError('HDAD近傍の同距離処理で不整合が生じました。')
    return list(strict) + list(tied), set(map(int, tied)), slots, len(tied)


def _inclusion_weight(indices, tied, slots, n_tied):
    # 大きな組合せ整数を作らず、固定された原子組の包含確率を積で評価する。
    r = sum(int(i in tied) for i in indices)
    if r > slots:
        return 0.
    weight = 1.
    for j in range(r):
        weight *= (slots - j) / (n_tied - j)
    return weight


def _angle(unit_a, unit_b):
    return math.atan2(float(np.linalg.norm(np.cross(unit_a, unit_b))),
                      float(np.dot(unit_a, unit_b)))


def describe(elements, coordinates):
    """水素を含む原座標から固定長float64ベクトルを返す。"""
    elements = tuple(map(str, elements))
    xyz = np.asarray(coordinates, dtype=np.float64)
    if not elements or set(elements) - set(SPECIES):
        raise ValueError('HDADはH/C/N/O/Fからなる非空の分子を必要とします。')
    if xyz.shape != (len(elements), 3) or not np.isfinite(xyz).all():
        raise ValueError('HDAD座標の形状または有限性が不正です。')
    definition = _definition()
    blocks = definition['blocks']
    out = np.zeros(len(definition['names']), dtype=np.float64)
    displacement = xyz[None, :, :] - xyz[:, None, :]
    distances = np.linalg.norm(displacement, axis=2)
    if len(elements) > 1 and np.any(distances[np.triu_indices(len(elements), 1)] <= ZERO_DISTANCE_ANGSTROM):
        raise ValueError('HDADに零長またはほぼ零長の原子間距離があります。')

    def deposit(key, value, weight=1.):
        start, knots = blocks[key]
        if value <= knots[0] or len(knots) == 1:
            out[start] += weight
        elif value >= knots[-1]:
            out[start + len(knots) - 1] += weight
        else:
            j = int(np.searchsorted(knots, value, side='right') - 1)
            fraction = (value - knots[j]) / (knots[j + 1] - knots[j])
            out[start + j] += weight * (1. - fraction)
            out[start + j + 1] += weight * fraction

    for i, j in combinations(range(len(elements)), 2):
        deposit(('dist',) + _pair(elements[i], elements[j]), float(distances[i, j]))

    for center in range(len(elements)):
        unit = np.zeros((len(elements), 3), dtype=np.float64)
        mask = np.arange(len(elements)) != center
        unit[mask] = displacement[center, mask] / distances[center, mask, None]
        neighbors, tied, slots, n_tied = _neighborhood(distances[center], center, 3)
        for j, k in combinations(neighbors, 2):
            weight = _inclusion_weight((j, k), tied, slots, n_tied)
            if weight:
                deposit(('ang', elements[center]) + _pair(elements[j], elements[k]),
                        _angle(unit[j], unit[k]), weight)
        neighbors, tied, slots, n_tied = _neighborhood(distances[center], center, 4)
        for axis in neighbors:
            others = [j for j in neighbors if j != axis]
            for j, k in combinations(others, 2):
                weight = _inclusion_weight((axis, j, k), tied, slots, n_tied)
                if not weight:
                    continue
                normal_a = np.cross(unit[axis], unit[j])
                normal_b = np.cross(unit[axis], unit[k])
                norm_a = float(np.linalg.norm(normal_a)); norm_b = float(np.linalg.norm(normal_b))
                if norm_a <= PLANE_SINE_TOLERANCE or norm_b <= PLANE_SINE_TOLERANCE:
                    continue
                normal_a /= norm_a; normal_b /= norm_b
                deposit(('dihed', elements[center], elements[axis]) + _pair(elements[j], elements[k]),
                        _angle(normal_a, normal_b), weight)
    if not np.isfinite(out).all():
        raise ValueError('HDADの計算結果が有限ではありません。')
    return out
