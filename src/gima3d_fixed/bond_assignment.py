"""QM9 XYZ の原子行へ、検証済み SMILES の結合を対応付ける。

座標や原子行を並べ替えない。等価な原子対応で得られる化学ラベルの集合を
完全に列挙する。複数の連結性、列挙打切り、不適合な化学状態は停止する。
返される各Molの記述子を等重みで平均するための入力であり、物理的な共鳴重みではない。
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import networkx as nx
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds

VERSION = "qm9_bond_assignment_mapping_symmetrized_v1_20261116"
ALLOWED_ELEMENTS = ("H", "C", "N", "O", "F")


class UnresolvedBondAssignment(ValueError):
    """構造を黙って変更せず、未解決の理由を監査情報へ残す。"""

    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _edges(mol):
    return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
            for b in mol.GetBonds()}


def _heavy_graph(mol):
    graph = nx.Graph()
    hydrogens = {}
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if atom.GetAtomicNum() != 1:
            hs = sorted(n.GetIdx() for n in atom.GetNeighbors()
                        if n.GetAtomicNum() == 1)
            hydrogens[i] = hs
            graph.add_node(i, element=atom.GetSymbol(), n_hydrogens=len(hs))
    for i, j in _edges(mol):
        if i in graph and j in graph:
            graph.add_edge(i, j)
    return graph, hydrogens


def _signature(mol):
    """XYZ 行に付与される化学ラベル。等価水素の順序は影響しない。"""
    atoms = tuple((a.GetAtomicNum(), a.GetFormalCharge(),
                   a.GetNumRadicalElectrons(), a.GetIsotope())
                  for a in mol.GetAtoms())
    bonds = tuple(sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                          max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                          float(b.GetBondTypeAsDouble()), bool(b.GetIsAromatic()))
                         for b in mol.GetBonds()))
    return atoms, bonds


def _canonical(mol):
    return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)),
                           canonical=True, isomericSmiles=False)


def _fail(audit, code, message):
    audit.update(status="unresolved", reason_code=code, reason=message)
    raise UnresolvedBondAssignment(message, audit)


def assign_bond_ensemble(elements, xyz, smiles_original, smiles_optimized,
                         *, max_isomorphisms=4096, max_resonance_structures=4096):
    """(XYZ 行順の RDKit Mol の tuple, audit) を返す。未解決なら明示例外。

    DetermineConnectivity の共有結合半径和×1.2規則を固定し、結合候補となる
    近接辺を全原子で評価する。近接辺すべてを化学結合と断定しない。
    最適化後 SMILES を優先し、parse不能または必要な連結性が
    異なる場合だけ原 SMILES を試す。全写像の異なる化学ラベルを重複なく保持する。
    全ラベルで連結性と化学グラフが同一であり、複数の場合は共鳴表現として
    RDKitで確認できる場合だけ採用する。返した集合はstressで固定して使う。
    各水素は幾何連結グラフ中で重原子ひとつに接続している必要がある。
    QM9 の中性・閉殻条件に合わせ、非零全電荷やRDKit不対電子を持つ候補は
    採用せず、次の公開SMILES候補を試す。全候補が不適合なら未解決とする。
    """
    elements = list(elements)
    xyz = np.asarray(xyz, dtype=np.float64)
    audit = {"version": VERSION, "rdkit_version": rdBase.rdkitVersion,
             "status": "checking", "connectivity_method":
             "RDKit DetermineConnectivity(useHueckel=False,useVdw=True,covFactor=1.2)",
             "geometry_role": "upper_bound_of_candidate_bonds_not_exact_chemical_connectivity",
             "mapping_rule": "element_and_H_count_preserving_spanning_subgraph_monomorphism",
             "candidate_order": ["smiles_optimized", "smiles_original"],
             "ensemble_rule": "uniform_average_over_distinct_label_assignments",
             "resonance_role": "equivalence_check_only_not_resonance_ensemble",
             "candidates": [], "coordinates_modified": False,
             "atom_order_modified": False}
    if (not elements or any(e not in ALLOWED_ELEMENTS for e in elements)
            or xyz.shape != (len(elements), 3) or not np.isfinite(xyz).all()):
        _fail(audit, "invalid_input", "元素・座標の形または有限性が不正です。")
    if int(max_isomorphisms) < 1:
        _fail(audit, "invalid_limit", "同型写像の上限は正の整数が必要です。")
    rw = Chem.RWMol()
    for element in elements:
        rw.AddAtom(Chem.Atom(element))
    geometry = rw.GetMol()
    conf = Chem.Conformer(len(elements))
    for i, row in enumerate(xyz):
        conf.SetAtomPosition(i, tuple(float(x) for x in row))
    geometry.AddConformer(conf, assignId=True)
    try:
        rdDetermineBonds.DetermineConnectivity(geometry, useHueckel=False,
                                              charge=0, useVdw=True, covFactor=1.2)
    except Exception as exc:
        _fail(audit, "geometry_connectivity_failed", str(exc))
    geometry_edges = _edges(geometry)
    audit["geometry_edges"] = [list(x) for x in sorted(geometry_edges)]
    bad_h = [a.GetIdx() for a in geometry.GetAtoms()
             if a.GetAtomicNum() == 1 and
             (a.GetDegree() != 1 or
              next(iter(a.GetNeighbors())).GetAtomicNum() == 1)]
    if bad_h:
        audit["unsupported_hydrogen_indices"] = bad_h
        _fail(audit, "hydrogen_connectivity_unresolved",
              "重原子1個に接続しない水素があるため個別確認が必要です。")
    target_graph, target_h = _heavy_graph(geometry)
    if not target_graph:
        _fail(audit, "no_heavy_atoms", "重原子を含まない構造は本QM9規則の対象外です。")
    element_counts = Counter(elements)
    for field, smiles in (("smiles_optimized", smiles_optimized),
                          ("smiles_original", smiles_original)):
        candidate = {"field": field, "smiles": str(smiles or "")}
        audit["candidates"].append(candidate)
        try:
            with rdBase.BlockLogs():
                template = Chem.MolFromSmiles(str(smiles or ""))
                template = None if template is None else Chem.AddHs(template)
        except Exception as exc:
            candidate.update(status="parse_failed", error=str(exc))
            continue
        if template is None or template.GetNumAtoms() == 0:
            candidate.update(status="parse_failed")
            continue
        if Counter(a.GetSymbol() for a in template.GetAtoms()) != element_counts:
            candidate.update(status="element_count_mismatch")
            continue
        candidate_charge = sum(a.GetFormalCharge() for a in template.GetAtoms())
        candidate_radicals = sum(a.GetNumRadicalElectrons() for a in template.GetAtoms())
        if candidate_charge != 0 or candidate_radicals != 0:
            candidate.update(status="not_neutral_closed_shell",
                             total_formal_charge=candidate_charge,
                             total_radical_electrons=candidate_radicals)
            continue
        nonstandard_h = [a.GetIdx() for a in template.GetAtoms()
                         if a.GetAtomicNum() == 1 and
                         (a.GetDegree() != 1 or a.GetFormalCharge() != 0 or
                          a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0)]
        if nonstandard_h:
            candidate.update(status="unsupported_hydrogen_state",
                             atom_indices=nonstandard_h)
            continue
        # 同じ分子のSMILES表記順にも依存しない固定テンプレート順を用いる。
        canonical_input = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(template)),
                                          canonical=True, isomericSmiles=True)
        template = Chem.AddHs(Chem.MolFromSmiles(canonical_input))
        source_graph, source_h = _heavy_graph(template)
        # target は幾何近接辺の上限、source は公開 SMILES の化学結合。
        # 全重原子を使用する単射なので、target の余分な近接辺だけを許容する。
        matcher = nx.algorithms.isomorphism.GraphMatcher(
            target_graph, source_graph,
            node_match=lambda a, b: a["element"] == b["element"] and
            a["n_hydrogens"] == b["n_hydrogens"])
        unique = {}
        count = 0
        for target_to_source in matcher.subgraph_monomorphisms_iter():
            heavy_mapping = {source: target for target, source in target_to_source.items()}
            count += 1
            if count > int(max_isomorphisms):
                candidate.update(status="mapping_limit", mappings_checked=count - 1)
                _fail(audit, "mapping_limit", "同型写像が多いため候補集合の完全性を保証できません。")
            mapping = dict(heavy_mapping)
            for old, new in heavy_mapping.items():
                mapping.update(zip(source_h[old], target_h[new]))
            if len(mapping) != len(elements) or len(set(mapping.values())) != len(elements):
                _fail(audit, "incomplete_atom_mapping", "全原子を一対一に対応付けできません。")
            order = [None] * len(elements)
            for old, new in mapping.items():
                order[new] = old
            mapped = Chem.RenumberAtoms(template, order)
            if not _edges(mapped).issubset(geometry_edges):
                _fail(audit, "internal_edge_mismatch", "対応付け後の結合が幾何近接候補に含まれません。")
            sig = _signature(mapped)
            if sig not in unique:
                unique[sig] = (mapped, mapping)
        if not unique:
            candidate.update(status="connectivity_mismatch", mappings_checked=0)
            continue
        edge_sets = {tuple(sorted(_edges(mol))) for mol, mapping in unique.values()}
        if len(edge_sets) != 1:
            candidate.update(status="ambiguous_connectivity", mappings_checked=count,
                             unique_labelled_assignments=len(unique),
                             unique_connectivities=len(edge_sets))
            _fail(audit, "ambiguous_connectivity",
                  "原子対応により結合の有無自体が変わるため、記述子の平均では解決しません。")
        # 原子対応の多重度ではなく、異なるXYZ行ラベルそれぞれに等重みを与える。
        signatures = sorted(unique)
        mols, mappings = [], []
        canonical_before = _canonical(template)
        for sig in signatures:
            mol, mapping = unique[sig]
            mol.RemoveAllConformers()
            mol.AddConformer(Chem.Conformer(conf), assignId=True)
            try:
                Chem.SanitizeMol(mol)
                if canonical_before != _canonical(mol):
                    _fail(audit, "chemical_identity_changed", "原子対応により化学グラフが変わりました。")
                Chem.AssignStereochemistryFrom3D(mol, confId=0, replaceExistingTags=True)
            except UnresolvedBondAssignment:
                raise
            except Exception as exc:
                candidate.update(status="sanitization_failed", error=str(exc))
                _fail(audit, "mapped_molecule_invalid", str(exc))
            if not np.array_equal(mol.GetConformer().GetPositions(), xyz):
                _fail(audit, "coordinates_changed", "対応付け中に座標が変化しました。")
            if [a.GetSymbol() for a in mol.GetAtoms()] != elements:
                _fail(audit, "atom_order_changed", "対応付け中に原子行が変化しました。")
            if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != 0:
                _fail(audit, "nonzero_total_charge", "QM9の中性分子条件に一致しません。")
            if sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) != 0:
                _fail(audit, "radical_candidate", "QM9の閉殻分子条件に一致しません。")
            mols.append(mol)
            mappings.append({str(k): int(v) for k, v in mapping.items()})
        resonance_count = 1
        if len(mols) > 1:
            if int(max_resonance_structures) < 1:
                _fail(audit, "invalid_resonance_limit", "共鳴表現の確認上限は正の整数が必要です。")
            # 元SMILESの双性イオン・C負電荷を同値性確認から除外しない。
            # UNCONSTRAINED_ANIONSは、共役基の全電荷が非負でもC負電荷を許す。
            # 共鳴列挙は同値性の確認にのみ使い、平均対象を勝手に増やさない。
            supplier = Chem.ResonanceMolSupplier(
                template, flags=(int(Chem.ResonanceFlags.ALLOW_CHARGE_SEPARATION) |
                                int(Chem.ResonanceFlags.UNCONSTRAINED_ANIONS)),
                maxStructs=int(max_resonance_structures) + 1)
            resonance_count = len(supplier)
            if resonance_count > int(max_resonance_structures):
                _fail(audit, "resonance_limit", "共鳴表現を完全に確認できる上限を超えています。")
            resonance_signatures = {_signature(m) for m in supplier}
            # 共鳴列挙器の原子順依存を持ち込まないよう、固定テンプレート順で照合する。
            first_mapping = unique[signatures[0]][1]
            source_order = [first_mapping[i] for i in range(len(elements))]
            pulled_back = [_signature(Chem.RenumberAtoms(m, source_order)) for m in mols]
            if any(sig not in resonance_signatures for sig in pulled_back):
                _fail(audit, "mapping_labels_not_resonance_equivalent",
                      "異なるラベル対応の共鳴同値性を確認できません。")
        candidate.update(status="accepted", mappings_checked=count,
                         unique_labelled_assignments=len(mols),
                         canonical_nonisomeric=canonical_before)
        chemical_edges = _edges(mols[0])
        audit.update(status="accepted", selected_smiles_field=field,
                     mappings_checked=count, unique_labelled_assignments=len(mols),
                     unique_connectivities=1, atom_mappings=mappings,
                     total_formal_charge=0, total_radical_electrons=0,
                     chemical_edges=[list(x) for x in sorted(chemical_edges)],
                     unused_geometry_contacts=[list(x) for x in sorted(geometry_edges - chemical_edges)],
                     all_chemical_bonds_in_geometry_candidates=True,
                     weights=[1.0 / len(mols)] * len(mols),
                     resonance_equivalence_checked=len(mols) > 1,
                     resonance_check_flags="ALLOW_CHARGE_SEPARATION|UNCONSTRAINED_ANIONS",
                     resonance_check_count=resonance_count,
                     distinct_label_sha256=[hashlib.sha256(json.dumps(sig).encode()).hexdigest()
                                            for sig in signatures],
                     chemical_label_set_sha256=hashlib.sha256(json.dumps(signatures).encode()).hexdigest())
        return tuple(mols), audit
    _fail(audit, "no_matching_public_smiles",
          "公開SMILESのいずれも座標由来連結性に対応しません。")


def assign_bonds(elements, xyz, smiles_original, smiles_optimized, **kwargs):
    """単一対応を必要とする旧consumer用。複数候補を黙って1個へ縮約しない。"""
    mols, audit = assign_bond_ensemble(elements, xyz, smiles_original, smiles_optimized, **kwargs)
    if len(mols) != 1:
        _fail(audit, "ensemble_consumer_required", "複数の等価対応には記述子平均consumerが必要です。")
    return mols[0], audit
