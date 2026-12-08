"""訓練集合だけで固定長の列定義と標準化を決める共通入口。

raw特徴の生成、固定長への射影、標準化、群除去を分離する。
予測・群除去・stressは同じ保存済みschemaとraw評価を共用する。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping
import copy
import hashlib
import json
import math
import tempfile

import numpy as np

from .dataset_policy import make_dataset_spec, assert_admissible_ids

VERSION = 'trace3d_fixed_descriptor_v1'
GROUPS = ('base_even', 'global', 'fixed_polarity', 'bond_polarity',
          'graph3d', 'angles', 'polar_joint3', 'torsion_even_odd', 'gasteiger')
QUOTAS = dict(zip(GROUPS, (1400, 64, 96, 300, 260, 220, 260, 420, 32)))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _plain(value):
    if isinstance(value, Mapping):return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    return value


def _policy(mode):
    if mode not in ('paper', 'smoke'):
        raise ValueError('modeはpaperまたはsmokeで指定してください。')
    return {'version': VERSION, 'mode': mode,
        'group_order': list(GROUPS),
        'quotas': QUOTAS if mode == 'paper' else {g: min(8, QUOTAS[g]) for g in GROUPS},
        'support_abs_threshold': 1e-12, 'minimum_support': 20 if mode == 'paper' else 1,
        'minimum_population_variance_exclusive': 1e-12,
        'candidate_pool_multiplier': 4, 'correlation_threshold_exclusive': 0.995,
        'correlation_sample': 'first_2048_saved_training_ids',
        'correlation_zero_subset_variance': 'full_training_Pearson_for_affected_pair',
        'candidate_order': 'descending_population_variance_then_lexicographic_name',
        'output_order': 'fixed_group_order_then_lexicographic_name',
        'statistics': 'float64_Kahan_sum_and_two_pass_centered_population_variance',
        'scaler': 'same_saved_train_population_mean_and_std_for_NN_and_stress',
        'scaler_floor': None, 'clipping': False,
        'nonfinite': 'raise', 'unseen_features': 'ignore_in_projection_and_report_separately',
        'targets_used': False,
        'basis_calibration': 'first_1500_saved_training_ids' if mode == 'paper' else 'smoke_training_ids_only',
        'basis_n_radial': 6, 'basis_n_angular': 5, 'basis_cutoff_A': 4.5,
        'basis_min_width': 0.08, 'basis_width_gap_multiplier': 0.65,
        'basis_quantile_range': [0.02, 0.98],
        'smoke_is_not_paper': mode == 'smoke'}


def _validated_basis(basis):
    value = _plain(basis)
    if not isinstance(value, dict):raise ValueError('basisは設定辞書で指定してください。')
    # JSONにできない値・非有限値を受け付けない。
    value = json.loads(json.dumps(value, allow_nan=False))
    if float(value.get('cutoff', -1)) != 4.5:
        raise ValueError('固定したcutoffは4.5 Åです。')
    for name, maximum in [('radial_centers', 6), ('angular_centers', 5)]:
        a = np.asarray(value.get(name, []), dtype=np.float64)
        if a.ndim != 1 or not 1 <= len(a) <= maximum or not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
            raise ValueError(name+'は昇順の重複しない有限値が必要です。')
        if name == 'radial_centers' and (np.any(a <= 0) or np.any(a > 4.5)):
            raise ValueError('距離基底の中心は0より大きく4.5 Å以下が必要です。')
        if name == 'angular_centers' and (np.any(a < -1) or np.any(a > 1)):
            raise ValueError('角度cos基底の中心は−1から1の範囲が必要です。')
    for key in ('radial_width', 'angular_width'):
        width = float(value.get(key, -1))
        if not math.isfinite(width) or width < 0.08:
            raise ValueError('基底の幅は有限で0.08以上が必要です。')
    if value.get('include_chirality') is not False or value.get('include_torsions') is not False:
        raise ValueError('baseのchirality/torsionsはFalseに固定します。')
    if int(value.get('max_topological_shell', -1)) != 4:
        raise ValueError('トポロジカルshellは4に固定します。')
    return value


def _validated_fit_ids(train_ids, dataset_hash, mode, calibration_ids=None):
    raw = list(train_ids)
    assert_admissible_ids(raw, '記述子fitの訓練集合')
    ids = [int(g) for g in raw]
    if not ids or len(set(ids)) != len(ids):raise ValueError('訓練IDに欠損または重複があります。')
    spec = make_dataset_spec()
    expected = spec['splits_by_gdb_id']['train']
    if mode == 'paper':
        if ids != expected or dataset_hash != spec['dataset_spec_sha256']:
            raise ValueError('論文用fitは固定した8000訓練ID・順序・dataset hashが必要です。')
        expected_calibration = ids[:1500]
    elif mode == 'smoke':
        if len(ids) > 64 or not set(ids) <= set(expected):
            raise ValueError('smokeは固定訓練集合に属する最大64分子だけで実行します。')
        expected_calibration = ids
    else:
        raise ValueError('不明なmodeです。')
    if not isinstance(dataset_hash, str) or not dataset_hash:
        raise ValueError('dataset hashが必要です。')
    calibration = expected_calibration if calibration_ids is None else list(calibration_ids)
    assert_admissible_ids(calibration, '基底較正の訓練集合')
    if calibration != expected_calibration:
        raise ValueError('基底較正IDが固定した訓練IDの先頭集合と一致しません。')
    return ids, [int(g) for g in calibration]


def _checked_raw(raw):
    if not isinstance(raw, Mapping):raise TypeError('raw特徴は名前と値の辞書で指定してください。')
    result = {}
    for name, value in raw.items():
        if not isinstance(name, str) or '::' not in name:
            raise ValueError('raw特徴名にはgroup::name形式が必要です。')
        group, local = name.split('::', 1)
        if group not in GROUPS or not local:raise ValueError('未知または不正な特徴群です: '+name)
        value = float(value)
        if not math.isfinite(value):raise ValueError('raw特徴に非有限値があります: '+name)
        result[name] = value
    return result


def _kahan(total, compensation, value):
    adjusted = value - compensation
    updated = total + adjusted
    return updated, (updated - total) - adjusted


@dataclass(frozen=True)
class FeatureEvaluation:
    """列選択前の一度の評価。異なる目的間で同じ入力を共用する。"""
    values: Mapping
    input_hash: str
    basis_hash: str

    def __post_init__(self):
        object.__setattr__(self, 'values', MappingProxyType(_checked_raw(self.values)))
        if not self.input_hash or not self.basis_hash:
            raise ValueError('評価済み特徴の入力・基底hashが必要です。')


class FrozenDescriptor:
    """保存済み基底・列順・scalerを予測、群除去、stressで共有する。"""
    _FROZEN_FIELDS = frozenset(('names', 'known_vocabulary', 'groups', 'mean',
        'scale', 'schema_hash', 'basis_hash', 'dataset_hash', 'mode',
        'train_ids', 'calibration_ids'))

    def __setattr__(self, name, value):
        if name in self._FROZEN_FIELDS and hasattr(self, name):
            raise AttributeError('保存済み記述子の構成値は再代入できません: '+name)
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if name in self._FROZEN_FIELDS:
            raise AttributeError('保存済み記述子の構成値は削除できません: '+name)
        object.__delattr__(self, name)

    def __init__(self, schema):
        data = _plain(schema)
        data = json.loads(json.dumps(data, allow_nan=False))
        expected_hash = data.pop('schema_hash', None)
        actual_hash = _digest(data)
        if expected_hash != actual_hash:
            raise ValueError('保存済みschemaのhashが一致しません。')
        mode = data.get('mode')
        if data.get('schema_version') != 1 or data.get('policy') != _policy(mode):
            raise ValueError('未知のschemaまたは選択・標準化規則です。')
        basis = _validated_basis(data['basis'])
        if data.get('basis_hash') != _digest(basis):raise ValueError('基底hashが一致しません。')
        ids, calibration = _validated_fit_ids(data['train_ids'], data['dataset_hash'], mode, data['calibration_ids'])
        names = data['names']; known = data['known_vocabulary']
        if names != [n for g in GROUPS for n in sorted(n for n in names if n.startswith(g+'::'))] or len(set(names)) != len(names):
            raise ValueError('選択列の順序・重複が不正です。')
        if known != sorted(set(known)) or not set(names) <= set(known):
            raise ValueError('訓練語彙と選択列が一致しません。')
        _checked_raw({n: 0.0 for n in known})
        mean = np.asarray(data['mean'], dtype=np.float64)
        scale = np.asarray(data['scale'], dtype=np.float64)
        if mean.shape != (len(names),) or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 1e-6):
            raise ValueError('保存済みscalerの形・有限性・標準偏差が不正です。')
        groups = {g: tuple(i for i, name in enumerate(names) if name.startswith(g+'::')) for g in GROUPS}
        if any(len(groups[g]) > data['policy']['quotas'][g] for g in GROUPS):
            raise ValueError('特徴群の列数が上限を超えています。')
        if mode == 'paper' and any(not groups[g] for g in GROUPS):
            raise ValueError('論文用schemaには全9群の非定数列が必要です。')
        if not names:raise ValueError('選択列が空です。')
        data['schema_hash'] = actual_hash
        self._schema = data
        self.names = tuple(names)
        self.known_vocabulary = tuple(known)
        self._known = frozenset(known)
        self.groups = MappingProxyType(groups)
        # bytesを所有者とするread-only配列で、scalerの偶発的変更を防ぐ。
        self.mean = np.frombuffer(mean.tobytes(), dtype=np.float64)
        self.scale = np.frombuffer(scale.tobytes(), dtype=np.float64)
        self.schema_hash = actual_hash
        self.basis_hash = data['basis_hash']
        self.dataset_hash = data['dataset_hash']
        self.mode = mode
        self.train_ids = tuple(ids)
        self.calibration_ids = tuple(calibration)

    @property
    def basis(self):return copy.deepcopy(self._schema['basis'])

    def to_dict(self):return copy.deepcopy(self._schema)

    @classmethod
    def from_dict(cls, value):return cls(value)

    def save(self, path):
        path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix+'.partial')
        temp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False))
        temp.replace(path)

    @classmethod
    def load(cls, path):return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def fit_from_cache(cls, train_ids, load_raw, basis, dataset_hash, mode='paper', calibration_ids=None):
        return fit_from_cache(train_ids, load_raw, basis, dataset_hash, mode, calibration_ids)

    def project(self, raw, standardize=False, drop_group=None):
        values = _checked_raw(raw)
        x = np.asarray([values.get(name, 0.0) for name in self.names], dtype=np.float64)
        if standardize:x = (x-self.mean)/self.scale
        if drop_group is not None:
            if drop_group not in self.groups:raise ValueError('未知の除去群です。')
            keep = np.ones(len(x), dtype=bool);keep[list(self.groups[drop_group])] = False;x = x[keep]
        if not np.isfinite(x).all():raise ValueError('射影・標準化後の特徴に非有限値があります。')
        return x

    def vocabulary_diagnostics(self, raw):
        values = _checked_raw(raw)
        unseen = sorted(k for k, v in values.items() if k not in self._known and abs(v) > 1e-12)
        selected = frozenset(self.names)
        pruned = sorted(k for k, v in values.items() if k in self._known and k not in selected and abs(v) > 1e-12)
        return {'n_unseen_active': len(unseen), 'unseen_active_names': unseen,
            'unseen_active_l1': math.fsum(abs(values[k]) for k in unseen),
            'n_known_unselected_active': len(pruned)}

    def evaluate(self, molecule):
        from .features import raw_features
        return FeatureEvaluation(raw_features(molecule, self.basis), molecule.input_hash, self.basis_hash)

    def consumer(self, molecule, kind='prediction', drop_group=None, standardize=True, evaluated=None):
        if kind not in ('prediction', 'stress', 'removal', 'group_removal'):
            raise ValueError('未知のconsumerです。')
        if kind in ('removal', 'group_removal') and drop_group is None:
            raise ValueError('群除去にはdrop_groupが必要です。')
        result = self.evaluate(molecule) if evaluated is None else evaluated
        if not isinstance(result, FeatureEvaluation) or result.input_hash != molecule.input_hash or result.basis_hash != self.basis_hash:
            raise ValueError('評価済み特徴の入力または基底が一致しません。')
        x = self.project(result.values, standardize, drop_group)
        signature = {'input_hash': result.input_hash, 'schema_hash': self.schema_hash,
            'basis_hash': self.basis_hash, 'kind': kind, 'drop_group': drop_group,
            'standardized': bool(standardize), 'dataset_hash': self.dataset_hash, 'mode': self.mode}
        return x, signature


def fit_from_cache(train_ids, load_raw, basis, dataset_hash, mode='paper', calibration_ids=None):
    """3回のcache読込で、語彙・分散・相関を訓練集合のみから確定する。

    相関候補は最大4×群上限。全候補の一時memmapを1個作成し、
    raw辞書を全分子分RAMへ保持しない。paper時の最大disk量は約0.8GB。
    """
    policy = _policy(mode);basis = _validated_basis(basis)
    ids, calibration = _validated_fit_ids(train_ids, dataset_hash, mode, calibration_ids)
    n = len(ids);stats = {};row_hashes = {}

    def row(gid, first=False):
        values = _checked_raw(load_raw(gid));h = _digest(values)
        if first:row_hashes[gid] = h
        elif row_hashes[gid] != h:raise ValueError(f'fitの途中でGDB{gid}のraw cacheが変わりました。')
        return values

    # 第1pass：ゼロを含む全訓練数を分母とし、補償和で平均を求める。
    for gid in ids:
        for name, value in row(gid, True).items():
            # 最初の観測値と完全一致フラグを保持する。厳密な定数を
            # 和/nの丸め誤差で非定数と誤認しないための判定に用いる。
            item = stats.setdefault(name, [0, 0.0, 0.0, 0, value, True])
            item[0] += int(abs(value) > 1e-12)
            item[1], item[2] = _kahan(item[1], item[2], value)
            item[3] += 1
            item[5] = item[5] and value == item[4]
    vocabulary = sorted(stats)
    constants = {name: item[4] for name, item in stats.items()
        if item[5] and (item[3] == n or item[4] == 0.0)}
    means = {name: constants.get(name, stats[name][1]/n) for name in vocabulary}
    centered = {name: [0.0, 0.0] for name in vocabulary}
    # 第2pass：差の二乗を直接集計。辞書にない値はゼロとして加える。
    for gid in ids:
        for name, value in row(gid).items():
            item = centered[name]
            item[0], item[1] = _kahan(item[0], item[1], (value-means[name])**2)
    variances = {name: 0.0 if name in constants else
        (centered[name][0]+(n-stats[name][3])*means[name]**2)/n for name in vocabulary}
    if not all(math.isfinite(v) and v >= 0 for v in variances.values()):
        raise ValueError('訓練分散が非有限または負です。')
    pools = {};eligible_counts = {}
    for group in GROUPS:
        candidates = [name for name in vocabulary if name.startswith(group+'::')
            and stats[name][0] >= policy['minimum_support'] and variances[name] > 1e-12]
        candidates.sort(key=lambda name: (-variances[name], name))
        eligible_counts[group] = len(candidates)
        pools[group] = candidates[:4*policy['quotas'][group]]
    pool_names = [name for group in GROUPS for name in pools[group]]
    if not pool_names:raise ValueError('支持数・分散の条件を満たす訓練特徴がありません。')
    offsets = {};offset = 0
    for group in GROUPS:
        offsets[group] = (offset, offset+len(pools[group]));offset += len(pools[group])
    pool_index = {name: i for i, name in enumerate(pool_names)}
    selected = [];selection_audit = {}
    with tempfile.TemporaryDirectory(prefix='trace3d_fit_') as directory:
        matrix = np.lib.format.open_memmap(Path(directory)/'correlation_pool.npy', mode='w+',
            dtype=np.float64, shape=(n, len(pool_names)))
        matrix[:] = 0.0
        # 第3pass：全群の候補を一度のcache走査で埋める。
        for i, gid in enumerate(ids):
            for name, value in row(gid).items():
                j = pool_index.get(name)
                if j is not None:matrix[i, j] = value
        matrix.flush()
        sample_size = min(2048, n)
        for group in GROUPS:
            start, stop = offsets[group];names = pools[group]
            if not names:
                selection_audit[group] = {'eligible': eligible_counts[group], 'pool': 0, 'selected': 0, 'full_train_fallback_pairs': 0}
                continue
            A = np.array(matrix[:sample_size, start:stop], dtype=np.float64, copy=True)
            # 非零定数も正確にゼロへ移してから中心化する。
            # 直接meanを引くと、定数0.1等でも平均の丸め誤差が残り、
            # 架空の相関1で列を除去してしまうことがある。
            A -= A[0].copy()
            A -= A.mean(axis=0)
            norms = np.linalg.norm(A, axis=0)
            np.divide(A, norms, out=A, where=norms > 0)
            chosen = [];fallback_pairs = 0

            @lru_cache(maxsize=32)
            def full_column(j):
                name = names[j]
                return (np.asarray(matrix[:, start+j])-means[name])/math.sqrt(n*variances[name])

            for j in range(len(names)):
                acceptable = True
                regular = [k for k in chosen if norms[k] > 0] if norms[j] > 0 else []
                if regular:
                    correlation = np.abs(A[:, regular].T @ A[:, j])
                    acceptable = bool(np.max(correlation) < 0.995)
                if acceptable:
                    fallback = [k for k in chosen if norms[j] == 0 or norms[k] == 0]
                    for k in fallback:
                        fallback_pairs += 1
                        if abs(float(np.dot(full_column(j), full_column(k)))) >= 0.995:
                            acceptable = False;break
                if acceptable:chosen.append(j)
                if len(chosen) >= policy['quotas'][group]:break
            selected.extend(sorted(names[j] for j in chosen))
            selection_audit[group] = {'eligible': eligible_counts[group], 'pool': len(names),
                'selected': len(chosen), 'full_train_fallback_pairs': fallback_pairs,
                'zero_variance_on_correlation_subset': int(np.count_nonzero(norms == 0))}
            full_column.cache_clear()
            del A
        del matrix
    schema = {'schema_version': 1, 'mode': mode, 'policy': policy,
        'basis': basis, 'basis_hash': _digest(basis), 'dataset_hash': dataset_hash,
        'train_ids': ids, 'calibration_ids': calibration,
        'names': selected, 'known_vocabulary': vocabulary,
        'mean': [means[name] for name in selected],
        'scale': [math.sqrt(variances[name]) for name in selected],
        'selected_support': [int(stats[name][0]) for name in selected],
        'selected_population_variance': [variances[name] for name in selected],
        'selection_audit': selection_audit,
        'training_raw_identity': _digest([[gid, row_hashes[gid]] for gid in ids]),
        'fit_cache_passes': 3, 'correlation_pool_disk_bytes': n*len(pool_names)*8,
        'targets_used': False, 'full_dataset_validation_passed': False,
        'notes': '設定・fit結果の固定であり、全件検証や物性学習の完了を意味しない。'}
    schema['schema_hash'] = _digest(schema)
    return FrozenDescriptor(schema)
