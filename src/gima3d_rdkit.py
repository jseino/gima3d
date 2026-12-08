"""RDKit比較表現。公式値を保ち、退化構造で不安定な2族だけ定義から除く。

RDKit-Allは保存先との互換性のための内部キーである。論文等では必ず
RDKit FP+2D+3D (stable subset) と表示する。除外は全分子で共通であり、
物性・学習結果・テスト集合の値を用いた列選択ではない。
"""
from __future__ import annotations

import copy
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

VERSION = 'GIMA3D_rdkit_stable_subset_1.0.0'
RD3_ARRAYS = (('AUTOCORR3D', 80), ('RDF', 210), ('MORSE', 224))
RD3_SCALARS = ('Asphericity', 'Eccentricity', 'InertialShapeFactor', 'NPR1', 'NPR2',
               'PMI1', 'PMI2', 'PMI3', 'RadiusOfGyration', 'SpherocityIndex')
EXCLUDED_FAMILIES = (('WHIM', 114), ('GETAWAY', 273))
DISPLAY_NAMES = {
    'RDKit-All': 'RDKit FP+2D+3D (stable subset)',
    'RDKit-FP+2D': 'RDKit FP+2D',
}
ROUNDING_STEP = .001
# 3桁丸めの境界をまたぐ場合の1量子と、その浮動小数点表現誤差のみ。
ROUNDING_ATOL = .001000001


def _molecule(value, coords=None):
    from gima3d_fixed.molecule import Molecule
    mol = value if isinstance(value, Molecule) else Molecule.from_dict(
        value['molecule'] if 'molecule' in value else value)
    return mol if coords is None else mol.with_coordinates(np.asarray(coords, dtype=np.float64))


class RDKitEngine:
    def __init__(self, method='RDKit-All'):
        if method not in DISPLAY_NAMES:
            raise ValueError('RDKit比較手法の指定が不正です: ' + str(method))
        from rdkit.Chem import Descriptors, rdFingerprintGenerator
        self.method = method
        self.names = []
        self.groups = []
        self.parity = []
        self.stages = {}
        self.quantization = []
        self.desc2 = list(Descriptors._descList)
        self.morgan = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=False)
        self._columns([f'Morgan_{j}' for j in range(2048)], 'fingerprint')
        self._columns([f'RDKit2D_{name}' for name, _ in self.desc2], 'rdkit_2d')
        self.stages['RDKit-FP+2D'] = list(range(len(self.names)))
        if method == 'RDKit-All':
            for family, width in RD3_ARRAYS:
                self._columns([f'RDKit3D_{family}_{j}' for j in range(width)],
                              'rdkit_3d', ROUNDING_STEP)
            self._columns([f'RDKit3D_{name}' for name in RD3_SCALARS], 'rdkit_3d')
        self.stages[method] = list(range(len(self.names)))
        self.versions = {'rdkit': version('rdkit')}
        self.settings = {
            'morgan': {'radius': 2, 'fpSize': 2048, 'includeChirality': False},
            'descriptor_2d_names': [name for name, _ in self.desc2],
            'explicit_hydrogens': True,
            'assignment_average': 'uniform_over_saved_complete_ensemble',
            'coordinate_source': 'saved_QM9_DFT; no_embedding_no_optimization',
            'array_3d': [list(item) for item in RD3_ARRAYS] if method == 'RDKit-All' else [],
            'scalar_3d': list(RD3_SCALARS) if method == 'RDKit-All' else [],
            'excluded_3d_families': [list(item) for item in EXCLUDED_FAMILIES] if method == 'RDKit-All' else [],
            'exclusion_scope': 'whole families, identical for every molecule; no target information',
            'exclusion_reason': 'WHIM: unstable near-degenerate principal axes; GETAWAY: undefined ISH for one-heavy-atom molecules',
            'nonfinite_policy': 'raise; no_zero_fill_no_nan_to_num',
            'quantization_policy': 'retain official 3-decimal outputs; invariance tolerance only; never round responses to zero',
            'source_release': 'Release_2026_09_2',
        }

    def _columns(self, names, group, quantum=0.):
        self.names.extend(names)
        self.groups.extend([group]*len(names))
        self.parity.extend([1]*len(names))
        self.quantization.extend([float(quantum)]*len(names))

    def schema(self):
        return {'method': self.method, 'display_name': DISPLAY_NAMES[self.method],
                'names': list(self.names), 'groups': list(self.groups),
                'parity': list(self.parity), 'stages': copy.deepcopy(self.stages),
                'raw_n_features': len(self.names),
                'raw_quantization_step': list(self.quantization)}

    def numeric_tolerance(self):
        # FP値は割当平均を含み得るが、幾何変換で変化する根拠はない。
        atol = [0. if group == 'fingerprint' else
                ROUNDING_ATOL if q else 1e-7
                for group, q in zip(self.groups, self.quantization)]
        return {'rtol': 1e-7, 'atol': atol,
                'reason': 'AUTOCORR3D/RDF/MORSE use std::round(1000*x)/1000 in official RDKit; permit one quantum only for these columns; no value modification'}

    def quantization_steps(self):
        """生列ごとの量子幅。訓練尺度で割ればstress距離の分解能上限に使える。"""
        return np.asarray(self.quantization, dtype=np.float64)

    def identity(self):
        return {'version': VERSION, 'method': self.method,
                'display_name': DISPLAY_NAMES[self.method],
                'settings': copy.deepcopy(self.settings), 'versions': dict(self.versions),
                'schema': self.schema(), 'numeric_tolerance': self.numeric_tolerance(),
                'module_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def describe(self, saved_record, coords=None):
        from gima3d_fixed.common_input import validated_mol
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        mol = _molecule(saved_record, coords)
        rows = []
        for member in mol.members:
            # 過去の配座に対応する計算済みプロパティを持ち込まない。
            fresh = validated_mol(member)
            fresh.ClearComputedProps()
            Chem.SanitizeMol(fresh)
            parts = [np.asarray(self.morgan.GetFingerprintAsNumPy(fresh), dtype=np.float64)]
            d2 = []
            for name, function in self.desc2:
                try:
                    d2.append(float(function(fresh)))
                except Exception as exc:
                    raise ValueError(f'RDKit 2D {name}: GDB{mol.gdb_id}') from exc
            parts.append(np.asarray(d2, dtype=np.float64))
            if self.method == 'RDKit-All':
                for family, width in RD3_ARRAYS:
                    values = np.asarray(getattr(rdMolDescriptors, 'Calc'+family)(fresh), dtype=np.float64)
                    if values.shape != (width,):
                        raise ValueError(f'RDKit {family} の列数が異なります: {values.shape}')
                    parts.append(values)
                parts.append(np.asarray([getattr(rdMolDescriptors, 'Calc'+name)(fresh)
                                         for name in RD3_SCALARS], dtype=np.float64))
            row = np.concatenate(parts)
            if row.shape != (len(self.names),) or not np.isfinite(row).all():
                bad = [self.names[i] for i in np.flatnonzero(~np.isfinite(row))]
                raise ValueError(f'GDB{mol.gdb_id}: RDKit値の形状・有限性の検査に失敗しました: {bad}')
            rows.append(row)
        if not rows:
            raise ValueError('原子割当集合が空です。')
        return np.mean(np.asarray(rows, dtype=np.float64), axis=0)


Engine = RDKitEngine
