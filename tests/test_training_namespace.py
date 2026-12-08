"""名称統一後の入力結合・モデル重み互換性を確認する。

過去のコードは履歴archiveから比較対象としてだけ読み取る。
全10,000分子の再計算や、本番の物性学習を代用するテストではない。
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import types
import zipfile

import pytest

from gima3d.reference import expected_source_results, PAPER_SCHEMA_HASH, PAPER_MATRIX_SHA256
from gima3d_fixed.common_input import digest
from gima3d_fixed.descriptor import FrozenDescriptor
from gima3d_fixed.pipeline import protocol_identity
from gima3d_next import core


ROOT = Path(__file__).resolve().parents[1]


def test_training_identity_binds_the_current_descriptor_runtime():
    current = protocol_identity("paper")
    assert core.EXPECTED == expected_source_results()
    assert core.EXPECTED["protocol_hash"] == digest(current)
    assert current["protocol"].startswith("GIMA3D_")
    assert core.EXPECTED["schema_hash"] == PAPER_SCHEMA_HASH
    assert core.EXPECTED["feature_matrix_sha256"] == PAPER_MATRIX_SHA256
    historical = json.loads((ROOT / "provenance/historical/frozen/protocol.json").read_text())
    assert digest(current) != digest(historical)


def test_training_and_published_schema_share_the_numeric_contract():
    descriptor = FrozenDescriptor.load(ROOT / "artifacts/frozen/descriptor_schema.json")
    assert descriptor.schema_hash == core.EXPECTED["schema_hash"]
    assert descriptor.dataset_hash == core.EXPECTED["dataset_hash"]
    assert len(descriptor.names) == 2756
    # 数学的な行列のtraceを表す特徴名は、ブランド名と区別して保持する。
    assert any(name.endswith("second_trace") for name in descriptor.names)


def test_all_active_training_imports_use_current_names():
    paths = list((ROOT / "src/gima3d_next").glob("*.py"))
    paths += list((ROOT / "src").glob("gima3d_*.py"))
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            # gima3dの内部モジュールに対して旧ブランドのimportを残さない。
            for module in modules:
                if "3d_" in module:
                    assert module.startswith("gima3d_"), (path, module)


def test_context_requires_native_input_verification_before_loading(tmp_path, monkeypatch):
    import gima3d.input_validation as native
    calls = []

    def reject(path, **kwargs):
        calls.append(Path(path))
        raise ValueError("unit-test: native verification rejected")

    monkeypatch.setattr(native, "verify_native_input", reject)
    source = tmp_path / "input"
    source.mkdir()
    with pytest.raises(ValueError, match="native verification rejected"):
        core.load_context(source, tmp_path / "scratch", {"targets": ["mu"]})
    assert calls == [source]
    assert not list(source.iterdir())


def test_run_identity_records_current_source_locations():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    identity = core.run_identity({"targets": ["mu"], "device": "cpu"})
    assert identity["source_results"] == expected_source_results()
    assert identity["version"] == "2.1.0"
    assert "gima3d_next/models.py" in identity["source_hashes"]
    assert "gima3d_fixed/descriptor.py" in identity["source_hashes"]
    assert "gima3d/paper_input.py" in identity["source_hashes"]
    assert all(name.split("/")[0] in {"gima3d", "gima3d_next", "gima3d_fixed"}
               for name in identity["source_hashes"])


def test_native_molecular_checkpoint_is_consumed_by_stress_and_baseline(tmp_path):
    import numpy as np
    from gima3d_fixed.checkpoint import RecordStore
    from gima3d_fixed.molecule import Molecule
    from gima3d_next.baseline import read_atomic_counts, read_molecule_records, SPECIES
    fixture = json.loads((ROOT / "examples/fixtures/qm9_small.json").read_text())["molecules"][:2]
    molecules = [Molecule.from_dict(row["molecule"]) for row in fixture]
    ids = [molecule.gdb_id for molecule in molecules]
    # 2件だけの入出力契約テスト。論文の全件検証報告は作らない。
    context = {"protocol_hash": "unit-native-record-contract",
               "dataset_hash": core.EXPECTED["dataset_hash"],
               "mode": "unit-test", "execution_ids": ids}
    source = tmp_path / "input"
    with RecordStore(source / "checkpoints", tmp_path / "scratch", "inputs", context, ids) as records:
        for molecule in molecules:
            records.put(molecule.gdb_id, {"molecule": molecule.to_dict(), "record_hash": "unit-test", "audit": {}})
    ctx = {"input_dir": source, "gdb_ids": ids,
           "summary": {key: context[key] for key in ("protocol_hash", "dataset_hash", "mode")}}
    saved, audit = read_molecule_records(ctx)
    assert audit["records_loaded"] == 2
    assert all(saved[gid]["molecule"]["schema"] == "GIMA3D_Molecule_v1" for gid in ids)
    counts, count_audit = read_atomic_counts(ctx)
    expected = [[list(molecule.elements).count(symbol) for symbol in SPECIES] for molecule in molecules]
    np.testing.assert_array_equal(counts, expected)
    assert count_audit["descriptor_recalculation"] is False


@pytest.mark.parametrize("family", ["mlp", "residual_flat", "residual_block"])
def test_model_predictions_and_weight_keys_match_archived_implementation(family):
    torch = pytest.importorskip("torch")
    from gima3d_next.models import DescriptorMLP, parameter_count
    with zipfile.ZipFile(ROOT / "provenance/historical/source_rc1.zip") as archive:
        names = [name for name in archive.namelist() if name.endswith("_next/models.py")]
        assert len(names) == 1
        source = archive.read(names[0]).decode()
    historical = types.ModuleType("_historical_model_reference_for_test")
    exec(compile(source, "<historical model reference>", "exec"), historical.__dict__)
    groups = {f"group_{i}": [2 * i, 2 * i + 1] for i in range(9)}
    options = dict(n_inputs=18, n_outputs=1, family=family, groups=groups,
                   width=16, depth=2, dropout=0.08, group_width=4)
    torch.manual_seed(11)
    previous = historical.DescriptorMLP(**options).eval()
    torch.manual_seed(11)
    current = DescriptorMLP(**options).eval()
    assert current.__class__.__module__ == "gima3d_next.models"
    assert list(current.state_dict()) == list(previous.state_dict())
    assert parameter_count(current) == historical.parameter_count(previous)
    for key, value in current.state_dict().items():
        torch.testing.assert_close(value, previous.state_dict()[key], rtol=0, atol=0)
    # 過去のstate_dictを新モジュールへ読み込んでも予測値を保持する。
    current.load_state_dict(previous.state_dict(), strict=True)
    inputs = torch.linspace(-1.0, 1.0, 5 * 18, dtype=torch.float32).reshape(5, 18)
    with torch.no_grad():
        torch.testing.assert_close(current(inputs), previous(inputs), rtol=0, atol=0)
