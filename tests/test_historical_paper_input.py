"""Original-input provenance and in-memory chemistry adaptation regressions."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from gima3d import historical, paper_input
from gima3d.reference import PAPER_SCHEMA_HASH, PAPER_MATRIX_SHA256
from gima3d_fixed.common_input import digest
from gima3d_fixed.molecule import Molecule
from gima3d_next import core

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def historical_molecules():
    return json.loads((ROOT / "provenance/historical/fixtures/qm9_small.json").read_text())["molecules"]


def test_input_kind_is_explicit_and_contracts_remain_distinct():
    source = paper_input.expected_input_contract({"input_kind": "historical-paper"})
    assert source == paper_input.historical_input_contract()
    assert source["feature_matrix_sha256"] == PAPER_MATRIX_SHA256
    assert source["protocol_hash"] != core.EXPECTED["protocol_hash"]
    assert source["schema_hash"] != PAPER_SCHEMA_HASH
    assert paper_input.expected_input_contract({}) == core.EXPECTED
    with pytest.raises(ValueError, match="input_kind"):
        paper_input.expected_input_contract({"input_kind": "automatic"})


def test_historical_descriptor_adapts_only_the_runtime_namespace():
    source = json.loads((ROOT / "provenance/historical/frozen/descriptor_schema.json").read_text())
    before = deepcopy(source)
    descriptor = paper_input.load_runtime_descriptor(source)
    assert source == before
    assert descriptor.schema_hash == PAPER_SCHEMA_HASH
    assert descriptor.schema_hash != source["schema_hash"]
    for name in ("basis", "names", "mean", "scale", "known_vocabulary", "training_raw_identity"):
        assert descriptor.to_dict()[name] == source[name]


def test_adaptation_preserves_every_candidate_label_coordinate_and_original_identity(historical_molecules):
    versions = historical.identity_versions(ROOT)
    current_fixture = {row["gdb_id"]: row for row in
                       json.loads((ROOT / "examples/fixtures/qm9_small.json").read_text())["molecules"]}
    for row in historical_molecules:
        source = row["molecule"]
        before = deepcopy(source)
        molecule = paper_input.adapt_molecule(source, ROOT)
        value = molecule.to_dict()
        assert source == before
        assert molecule.gdb_id == source["gdb_id"]
        assert list(molecule.elements) == source["elements"]
        np.testing.assert_array_equal(molecule.coordinates, source["xyz"])
        assert value["weight_rule"] == source["weight_rule"]
        assert len(value["members"]) == source["n_assignments"]
        assert [m["labels"] for m in value["members"]] == [m["labels"] for m in source["members"]]
        assert historical.historical_molecule_identity(value, versions) == source["input_hash"]
        assert value["input_hash"] != source["input_hash"]
        # An independent current-format fixture was rebuilt from official QM9.
        assert value["input_hash"] == current_fixture[row["gdb_id"]]["molecule"]["input_hash"]
        assert Molecule.from_dict(value).input_hash == molecule.input_hash


def test_adapter_checks_source_serialization_before_constructing_current_molecule(historical_molecules):
    value = deepcopy(historical_molecules[0]["molecule"])
    value["xyz"][0][0] += 0.1
    with pytest.raises(ValueError, match="serialization SHA256"):
        paper_input.adapt_molecule(value)


def test_adapter_checks_rdkit_binary_against_the_hashed_chemical_labels(historical_molecules):
    value = deepcopy(historical_molecules[0]["molecule"])
    value["members"][0]["mol_binary_b64"] = historical_molecules[1]["molecule"]["members"][0]["mol_binary_b64"]
    value["serialization_sha256"] = digest({k: v for k, v in value.items() if k != "serialization_sha256"})
    with pytest.raises(ValueError):
        paper_input.adapt_molecule(value)


def test_explicit_historical_context_requires_complete_original_verification(tmp_path, monkeypatch):
    calls = []
    def reject(path, **kwargs):
        calls.append(Path(path))
        raise ValueError("complete original verification rejected")
    monkeypatch.setattr(paper_input, "verify_paper_input", reject)
    source = tmp_path / "original"
    source.mkdir()
    with pytest.raises(ValueError, match="complete original verification rejected"):
        core.load_context(source, tmp_path / "scratch", {"input_kind": "historical-paper", "targets": ["mu"]})
    assert calls == [source]
    assert list(source.iterdir()) == []


def test_new_training_identity_binds_original_source_and_current_code(monkeypatch):
    monkeypatch.setattr(core, "runtime_identity", lambda: {"test_runtime": True})
    config = {"input_kind": "historical-paper", "targets": ["mu"]}
    identity = core.run_identity(config)
    assert identity["source_results"] == paper_input.historical_input_contract()
    assert identity["input_kind"] == "historical-paper"
    assert identity["software"] == {"test_runtime": True}
    assert identity["source_hashes"]["gima3d/paper_input.py"] == core.sha_file(ROOT / "src/gima3d/paper_input.py")
    assert "gima3d_next/train.py" in identity["source_hashes"]
    assert "gima3d_fixed/features.py" in identity["source_hashes"]


@pytest.mark.parametrize('changed_field', ['input_kind', 'input_adapter'])
def test_external_stress_does_not_reuse_a_cache_from_another_adapter(tmp_path, changed_field):
    import gima3d_external_stress as external_stress
    source_contract = paper_input.historical_input_contract()
    ctx = {'summary': source_contract, 'input_kind': 'historical-paper',
           'manifest': {'input_adapter': {'current_execution': {
               'source_hashes': {'adapter': 'current'},
               'runtime': {'python': '3.12.16', 'numpy': '2.3.5', 'rdkit': '2026.09.2', 'networkx': '3.7'}}}}}
    source = {**{k: v for k, v in source_contract.items() if k != 'feature_matrix_sha256'},
              'matrix_sha256': source_contract['feature_matrix_sha256'],
              'input_kind': ctx['input_kind'], 'input_adapter': deepcopy(ctx['manifest']['input_adapter'])}
    if changed_field == 'input_kind':
        source[changed_field] = 'native'
    else:
        source['input_adapter']['current_execution']['source_hashes']['adapter'] = 'different'
    source_hash = digest(source)
    folder = tmp_path / 'stress'
    cache = folder / 'feature_cache' / source_hash[:20]
    cache.mkdir(parents=True)
    (folder / 'stress_summary.json').write_text(json.dumps({'status': 'passed'}))
    (folder / 'stress_preflight.json').write_text(json.dumps({'feature_context_sha256': source_hash}))
    (cache / 'identity.json').write_text(json.dumps(source))
    with pytest.raises(ValueError, match='一致候補: 0'):
        external_stress._gima_folder(ctx, tmp_path)


def test_parallel_comparison_preserves_records_and_only_normalizes_supported_python():
    from gima3d_parallel import scientific_receipt
    first = {'input_kind': 'historical-paper', 'input_dir': '/first/mount',
             'source': paper_input.historical_input_contract(),
             'input_adapter': {'original_files_sha256': {'original': 'unchanged'},
                 'current_execution': {'source_hashes': {'adapter': 'same-code'},
                     'runtime': {'python': '3.12.16', 'numpy': '2.3.5',
                                 'rdkit': '2026.09.2', 'networkx': '3.7'}}}}
    second = deepcopy(first)
    second['input_dir'] = '/second/mount'
    second['input_adapter']['current_execution']['runtime']['python'] = '3.13.16'
    before = deepcopy((first, second))
    assert scientific_receipt(first) == scientific_receipt(second)
    assert (first, second) == before
    second['input_adapter']['current_execution']['source_hashes']['adapter'] = 'other-code'
    assert scientific_receipt(first) != scientific_receipt(second)
    second = deepcopy(first)
    second['input_adapter']['current_execution']['runtime']['rdkit'] = 'another-version'
    assert scientific_receipt(first) != scientific_receipt(second)
    second['input_adapter']['current_execution']['runtime']['python'] = '3.14.0'
    with pytest.raises(ValueError, match='3.12/3.13'):
        scientific_receipt(second)


def test_comparator_context_accepts_supported_worker_python_without_accepting_other_code(monkeypatch):
    import types
    import gima3d_external_run as external
    current_receipt = {'input_kind': 'historical-paper',
        'input_adapter': {'current_execution': {'source_hashes': {'adapter': 'fixed'},
            'runtime': {'python': '3.12.16', 'numpy': '2.3.5', 'rdkit': '2026.09.2', 'networkx': '3.7'}}}}
    saved_receipt = deepcopy(current_receipt)
    saved_receipt['input_adapter']['current_execution']['runtime']['python'] = '3.13.16'
    engine = types.SimpleNamespace(identity=lambda: {'engine': 'unit'}, schema=lambda: {'schema': 'unit'})
    monkeypatch.setattr(external, '_engine', lambda method: engine)
    monkeypatch.setattr(external, '_source_hashes', lambda: {'addon': 'fixed'})
    monkeypatch.setattr(core, 'run_identity', lambda config: {'source_hashes': {'training': 'fixed'}})
    ctx = {'manifest': current_receipt, 'gdb_ids': [1, 2, 3],
           'splits': {'train': [0], 'valid': [1], 'test': [2]}}
    identity = {'version': external.VERSION, 'method': 'RDKit-All', 'synthetic': True,
                'addon_sources': {'addon': 'fixed'}, 'source_hashes': {'training': 'fixed'},
                'engine': engine.identity(), 'engine_schema': engine.schema(),
                'configuration': {'models': ['ridge'], 'device': 'cpu'},
                'gima_contract': saved_receipt, 'gdb_ids': [1, 2, 3],
                'splits_by_gdb_id': {'train': [1], 'valid': [2], 'test': [3]}}
    before = deepcopy(identity)
    external._check_identity(identity, ctx)
    assert identity == before
    identity['gima_contract']['input_adapter']['current_execution']['source_hashes']['adapter'] = 'other-code'
    with pytest.raises(ValueError, match='比較計算の入力'):
        external._check_identity(identity, ctx)
