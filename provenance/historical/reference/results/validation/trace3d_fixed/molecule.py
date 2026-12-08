"""等価な原子対応の完全な集合を全consumerと座標変形で共用する。"""
from __future__ import annotations
from dataclasses import dataclass
import base64
import copy
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from .bond_assignment import assign_bond_ensemble
from .common_input import CommonStructure, validated_mol, digest, gasteiger_charges
from .dataset_policy import assert_admissible_ids
from . import geometry

VERSION = 'trace_molecule_mapping_ensemble_frozen_v1_20261116'
WEIGHT_RULE = 'uniform_over_unique_labelled_assignments'
SERIALIZATION_SCHEMA = 'TRACE3D_Molecule_v1'

@dataclass(frozen=True)
class Molecule:
    """単一対応も同じ型で扱う。SMILESや教師電荷を記述子へ渡さない。"""
    members: tuple[CommonStructure, ...]

    def __post_init__(self):
        object.__setattr__(self, 'members', tuple(self.members))
        if not self.members:
            raise ValueError('原子対応がありません。')
        first = self.members[0]
        signatures = set()
        edges = lambda s: frozenset((min(i,j), max(i,j)) for i,j,_ in s.bonds)
        for s in self.members:
            validated_mol(s)
            if s.gdb_id != first.gdb_id or s.elements != first.elements or not np.array_equal(s.coordinates, first.coordinates):
                raise ValueError('割当間で分子ID・元素行・座標が一致しません。')
            if edges(s) != edges(first):
                raise ValueError('結合のつながり自体が異なる候補は平均しません。')
            if s.graph_hash in signatures:
                raise ValueError('化学ラベルの重複割当があります。')
            signatures.add(s.graph_hash)
            gasteiger_charges(s)

    @classmethod
    def from_record(cls, record):
        assert_admissible_ids([record['gdb_id']], '等価原子対応の入力')
        mols, audit = assign_bond_ensemble(record['elements'], record['xyz'],
            record['smiles_original'], record['smiles_optimized'])
        members = tuple(CommonStructure.from_mol(record['gdb_id'], m,
            record['elements'], record['xyz']) for m in mols)
        if len(members) != audit['unique_labelled_assignments']:
            raise ValueError('完全列挙した原子対応の件数と一致しません。')
        result = cls(members)
        audit = {**audit, 'gdb_id': result.gdb_id, 'input_hash': result.input_hash,
            'member_input_hashes': sorted(s.input_hash for s in members)}
        return result, audit

    @property
    def gdb_id(self): return self.members[0].gdb_id
    @property
    def elements(self): return self.members[0].elements
    @property
    def coordinates(self): return self.members[0].coordinates
    @property
    def input_hash(self):
        return digest({'version': VERSION,
            'member_input_hashes': sorted(s.input_hash for s in self.members),
            'weight_rule': WEIGHT_RULE})

    def with_coordinates(self, xyz):
        return type(self)(tuple(s.with_coordinates(xyz) for s in self.members))

    def permuted(self, permutation):
        return type(self)(tuple(s.permuted(permutation) for s in self.members))

    def _check_spec(self, spec):
        if spec is not None and 'source_input_hash' in spec and spec['source_input_hash'] != self.input_hash:
            raise ValueError('保存した変形対象と現在の分子・座標が一致しません。')

    def _bind_spec(self, spec):
        if spec is None: return None
        return {**copy.deepcopy(spec), 'source_input_hash': self.input_hash,
            'gdb_id': self.gdb_id, 'n_assignments': len(self.members)}

    def deform(self, kind, level=0., spec=None, seed=73, cutoff=4.5):
        self._check_spec(spec)
        # 全割当のconnectivityは同じ。変形する原子と座標は一度だけ決める。
        first, audit = geometry.deform(self.members[0], kind, level, spec, seed, cutoff)
        if first is None: return None, audit
        result = (self.permuted(audit['new_to_old_atom_indices']) if kind == 'permutation'
                  else self.with_coordinates(first.coordinates))
        audit.update(assignment_ensemble_held_fixed=True, n_assignments=len(self.members),
            source_input_hash=self.input_hash, transformed_input_hash=result.input_hash)
        return result, audit

    def local_spec(self):
        result = geometry.select_local(self.members[0])
        return {**result, 'stretch': self._bind_spec(result['stretch']),
            'bend': self._bind_spec(result['bend'])}

    def torsion_spec(self):
        # 多重結合等のラベルにより回転可能性が変わる辺は選ばない。
        sets = []
        for s in self.members:
            mol = validated_mol(s)
            sets.append({tuple(sorted(map(int, pair)))
                for pair in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts)})
        common = set.intersection(*sets)
        return self._bind_spec(geometry._torsion_spec(self.members[0], sorted(common)))

    def torsion_scan(self, spec, angles_deg, cutoff=4.5):
        self._check_spec(spec)
        if spec is None:
            raise ValueError('ねじれ変形の対象経路がありません。')
        results, audits = geometry.torsion_scan(self.members[0], spec, angles_deg, cutoff)
        transformed = [None if s is None else self.with_coordinates(s.coordinates) for s in results]
        for result, audit in zip(transformed, audits):
            audit.update(assignment_ensemble_held_fixed=True, n_assignments=len(self.members),
                source_input_hash=self.input_hash,
                transformed_input_hash=None if result is None else result.input_hash)
        return transformed, audits

    def to_dict(self):
        """全候補を倍精度座標のまま保存する。教師電荷・目的値は含めない。"""
        result = {'schema': SERIALIZATION_SCHEMA, 'version': VERSION,
            'gdb_id': self.gdb_id, 'elements': list(self.elements),
            'xyz': self.coordinates.tolist(), 'weight_rule': WEIGHT_RULE,
            'n_assignments': len(self.members),
            'members': [{'labels': s.labels,
                'mol_binary_b64': base64.b64encode(s._mol_binary).decode('ascii'),
                'graph_hash': s.graph_hash, 'input_hash': s.input_hash}
                for s in sorted(self.members, key=lambda member: member.graph_hash)],
            'input_hash': self.input_hash}
        result['serialization_sha256'] = digest(result)
        return result

    @classmethod
    def from_dict(cls, value):
        """cacheの形式、全候補数、ラベル、座標、識別情報を確認して復元する。"""
        allowed = {'schema','version','gdb_id','elements','xyz','weight_rule',
            'n_assignments','members','input_hash','serialization_sha256'}
        if not isinstance(value, dict) or set(value) != allowed:
            raise ValueError('保存した分子の項目が共通schemaに一致しません。')
        if value['schema'] != SERIALIZATION_SCHEMA or value['version'] != VERSION or value['weight_rule'] != WEIGHT_RULE:
            raise ValueError('保存した分子のschema・版・平均規則が一致しません。')
        payload = {k: v for k,v in value.items() if k != 'serialization_sha256'}
        if digest(payload) != value['serialization_sha256']:
            raise ValueError('保存した分子の識別情報が一致しません。')
        assert_admissible_ids([value['gdb_id']], '保存した共通分子')
        if not isinstance(value['members'], list) or len(value['members']) != value['n_assignments']:
            raise ValueError('保存した原子対応の全候補数が一致しません。')
        members = []
        for row in value['members']:
            if set(row) != {'labels','mol_binary_b64','graph_hash','input_hash'}:
                raise ValueError('保存した原子対応の項目が一致しません。')
            mol = Chem.Mol(base64.b64decode(row['mol_binary_b64'], validate=True))
            s = CommonStructure.from_mol(value['gdb_id'], mol, value['elements'], value['xyz'])
            if s.labels != row['labels'] or s.graph_hash != row['graph_hash'] or s.input_hash != row['input_hash']:
                raise ValueError('復元した原子対応のラベルまたは識別情報が一致しません。')
            members.append(s)
        result = cls(tuple(members))
        if result.input_hash != value['input_hash']:
            raise ValueError('全候補を復元した分子の識別情報が一致しません。')
        return result

AssignmentEnsemble = Molecule
