"""TRACE-3Dの共通入力。座標・結合・電子状態を同じ原子順で保持する。"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
from .dataset_policy import assert_admissible_ids

VERSION = 'trace_common_structure_frozen_v1_20261116'

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def molecule_labels(mol):
    return {'elements': [a.GetSymbol() for a in mol.GetAtoms()],
        'formal_charges': [a.GetFormalCharge() for a in mol.GetAtoms()],
        'radical_electrons': [a.GetNumRadicalElectrons() for a in mol.GetAtoms()],
        'aromatic_atoms': [a.GetIsAromatic() for a in mol.GetAtoms()],
        'isotopes': [a.GetIsotope() for a in mol.GetAtoms()],
        'bonds': sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), float(b.GetBondTypeAsDouble()),
            bool(b.GetIsAromatic())) for b in mol.GetBonds())}

@dataclass(frozen=True)
class CommonStructure:
    """検証済みMolからのみ構築する。QM9 Mulliken電荷は入力しない。"""
    gdb_id: int
    _mol_binary: bytes
    _labels_json: str
    coordinates: np.ndarray

    def __post_init__(self):
        # dataclassの直接constructorもfactoryと同じ化学条件を満たす必要がある。
        # 座標は不変bytesを所有者にして、WRITEABLEの再有効化も防ぐ。
        assert_admissible_ids([self.gdb_id], '共通構造の作成')
        if not isinstance(self._mol_binary, bytes) or not isinstance(self._labels_json, str):
            raise TypeError('共通構造にはMolのbytesとラベルのJSON文字列が必要です。')
        mol = Chem.Mol(self._mol_binary)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError('空でないMolが必要です。')
        Chem.SanitizeMol(mol)
        if mol.GetNumConformers() != 1:
            raise ValueError('3D座標を1組だけ持つMolが必要です。')
        if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
            raise ValueError('暗黙の水素があります。全水素を明示した入力が必要です。')
        labels = molecule_labels(mol)
        if any(e not in ('H', 'C', 'N', 'O', 'F') for e in labels['elements']):
            raise ValueError('今回のQM9に含まれない元素があります。')
        if sum(labels['formal_charges']) != 0 or any(labels['radical_electrons']):
            raise ValueError('今回のQM9では中性・閉殻の化学状態が必要です。')
        xyz = np.asarray(self.coordinates, dtype=np.float64)
        if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
            raise ValueError('座標の形状または有限性が不正です。')
        if json.loads(json.dumps(labels)) != json.loads(self._labels_json):
            raise ValueError('保存Molと結合・電子状態の識別情報が一致しません。')
        if not np.array_equal(mol.GetConformer().GetPositions(), xyz):
            raise ValueError('保存Molと座標が一致しません。')
        frozen_xyz = np.frombuffer(xyz.tobytes(), dtype=np.float64).reshape(xyz.shape)
        object.__setattr__(self, 'gdb_id', int(self.gdb_id))
        object.__setattr__(self, 'coordinates', frozen_xyz)

    @classmethod
    def from_mol(cls, gdb_id, mol, expected_elements=None, expected_xyz=None):
        assert_admissible_ids([gdb_id], '共通構造の作成')
        copy = Chem.Mol(mol)
        Chem.SanitizeMol(copy)
        if copy.GetNumConformers() != 1:
            raise ValueError('3D座標を1組だけ持つMolが必要です。')
        if any(a.GetNumImplicitHs() for a in copy.GetAtoms()):
            raise ValueError('暗黙の水素があります。全水素を明示した入力が必要です。')
        labels = molecule_labels(copy)
        if any(a.GetSymbol() not in ('H', 'C', 'N', 'O', 'F') for a in copy.GetAtoms()):
            raise ValueError('今回のQM9に含まれない元素があります。')
        if sum(labels['formal_charges']) != 0 or any(labels['radical_electrons']):
            raise ValueError('今回のQM9では中性・閉殻の化学状態が必要です。')
        xyz = np.array(copy.GetConformer().GetPositions(), dtype=np.float64, copy=True)
        if not np.isfinite(xyz).all():
            raise ValueError('座標に非有限値があります。')
        if expected_elements is not None and labels['elements'] != list(expected_elements):
            raise ValueError('XYZの元素行順が変わっています。')
        if expected_xyz is not None and not np.array_equal(xyz, np.asarray(expected_xyz)):
            raise ValueError('QM9の座標が変更されています。')
        xyz.setflags(write=False)
        # RDKitの既定binary保存は座標をfloat32へ丸めるため、倍精度を明示する。
        flags = int(Chem.PropertyPickleOptions.AllProps) | int(Chem.PropertyPickleOptions.CoordsAsDouble)
        return cls(int(gdb_id), copy.ToBinary(flags), json.dumps(labels, sort_keys=True), xyz)

    @property
    def labels(self): return json.loads(self._labels_json)
    @property
    def elements(self): return tuple(self.labels['elements'])
    @property
    def bonds(self): return tuple((i, j, bo) for i, j, bo, aromatic in self.labels['bonds'])
    @property
    def formal_charges(self): return np.asarray(self.labels['formal_charges'], dtype=int)
    @property
    def radical_electrons(self): return np.asarray(self.labels['radical_electrons'], dtype=int)
    @property
    def partial_charges(self): return None
    @property
    def graph_hash(self): return digest(self.labels)
    @property
    def input_hash(self):
        return digest({'gdb_id': self.gdb_id, 'graph': self.labels,
            'coordinates': self.coordinates.tolist(), 'version': VERSION})

    def with_coordinates(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != self.coordinates.shape or not np.isfinite(xyz).all():
            raise ValueError('変形座標の形状または有限性が不正です。')
        mol = validated_mol(self)
        for i, p in enumerate(xyz): mol.GetConformer().SetAtomPosition(i, tuple(map(float, p)))
        result = CommonStructure.from_mol(self.gdb_id, mol, self.elements, xyz)
        if result.graph_hash != self.graph_hash:
            raise ValueError('座標変形で結合・電子状態が変わりました。')
        return result

    def permuted(self, new_to_old):
        p = np.asarray(new_to_old)
        # 0.0のような整数値floatも受け付けず、原子indicesは整数型に限定する。
        # 非整数の切り捨てやbooleanの0/1解釈で別の置換に変えない。
        original_values = np.asarray(new_to_old, dtype=object)
        if (p.ndim != 1 or p.dtype.kind not in ('i', 'u')
                or any(isinstance(v, (bool, np.bool_)) for v in original_values.flat)):
            raise ValueError('原子置換indicesは1次元の整数型配列で指定してください。')
        if sorted(p.tolist()) != list(range(len(self.elements))):
            raise ValueError('原子置換が全単射ではありません。')
        mol = Chem.RenumberAtoms(validated_mol(self), p.tolist())
        return CommonStructure.from_mol(self.gdb_id, mol,
            [self.elements[i] for i in p], self.coordinates[p])

def validated_mol(structure):
    if not isinstance(structure, CommonStructure):
        raise TypeError('未検証の旧構造は受け付けません。共通読込処理を使用してください。')
    assert_admissible_ids([structure.gdb_id], '共通構造の使用')
    mol = Chem.Mol(structure._mol_binary)
    if molecule_labels(mol) != structure.labels:
        # JSONはtupleをlistに変換するため正規化して比較する。
        if json.loads(json.dumps(molecule_labels(mol))) != structure.labels:
            raise ValueError('保存Molと結合・電子状態の識別情報が一致しません。')
    if not np.array_equal(mol.GetConformer().GetPositions(), structure.coordinates):
        raise ValueError('保存Molと座標が一致しません。')
    return mol

def gasteiger_charges(structure):
    """形式電荷を保持し、失敗・非有限値・総電荷不一致は例外にする。"""
    mol = validated_mol(structure)
    rdPartialCharges.ComputeGasteigerCharges(mol, nIter=12, throwOnParamFailure=True)
    q = np.array([float(a.GetProp('_GasteigerCharge')) for a in mol.GetAtoms()])
    if not np.isfinite(q).all():
        raise ValueError(f'GDB{structure.gdb_id}: Gasteiger電荷が非有限です。')
    expected = float(sum(a.GetFormalCharge() for a in mol.GetAtoms()))
    if abs(float(q.sum()) - expected) > 1e-6:
        raise ValueError(f'GDB{structure.gdb_id}: Gasteiger電荷の総和が形式電荷と一致しません。')
    # QM9は全体として中性。旧実装との違いを増やさず、数値丸めだけ除く。
    if expected != 0:
        raise ValueError('今回のQM9プロトコルでは全体電荷0が必要です。')
    return q - q.mean()

def consumer_signature(structure):
    """予測・群除去・stressの共通入力契約。"""
    q = gasteiger_charges(structure)
    return {'input_hash': structure.input_hash, 'graph_hash': structure.graph_hash,
        'gasteiger_sha256': hashlib.sha256(q.tobytes()).hexdigest(),
        'formal_charge_sum': int(structure.formal_charges.sum())}

