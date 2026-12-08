"""Scientific regression tests against archived, real QM9 fixtures.

The fixtures retain original coordinates, chemical-label assignment ensembles,
and raw feature values from the archived smoke run. Molecules are rebuilt from
the official raw records with the current GIMA serialization. These tests check
descriptor equivalence and do not measure property prediction accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gima3d_fixed.dataset_policy import make_dataset_spec
from gima3d_fixed.descriptor import FrozenDescriptor, GROUPS
from gima3d_fixed.features import compare_raw, mirror_sign, raw_features
from gima3d_fixed.molecule import Molecule


FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "fixtures"
GDB_IDS = (4, 271, 4671, 8404)


@pytest.fixture(scope="module")
def archived():
    data = json.loads((FIXTURES / "qm9_small.json").read_text(encoding="utf-8"))
    return {row["gdb_id"]: row for row in data["molecules"]}


@pytest.fixture(scope="module")
def descriptor():
    return FrozenDescriptor.load(FIXTURES / "smoke_descriptor_schema.json")


@pytest.fixture(scope="module")
def molecules(archived):
    return {gid: Molecule.from_dict(row["molecule"]) for gid, row in archived.items()}


@pytest.fixture(scope="module")
def evaluated(molecules, descriptor):
    return {gid: descriptor.evaluate(mol) for gid, mol in molecules.items()}


@pytest.mark.parametrize("gid", GDB_IDS)
def test_archived_raw_values(gid, archived, evaluated, descriptor):
    """Protect the formulas against accidental numerical or labeling changes."""
    assert archived[gid]["basis_hash"] == descriptor.basis_hash
    result = compare_raw(archived[gid]["expected_raw_features"], evaluated[gid].values)
    assert result["passed"], result


@pytest.mark.parametrize("gid", GDB_IDS)
@pytest.mark.parametrize("kind", ("translation", "rotation", "permutation", "mirror"))
def test_geometric_invariance_and_mirror_parity(gid, kind, molecules, evaluated, descriptor):
    """Check every raw channel, including channels outside the frozen schema."""
    transformed, audit = molecules[gid].deform(kind, seed=73)
    assert audit["valid"] and transformed is not None, audit
    actual = raw_features(transformed, descriptor.basis)
    result = compare_raw(evaluated[gid].values, actual, mirror=kind == "mirror")
    assert result["passed"], result


def test_nonzero_odd_channels_and_standardized_mirror_contract(molecules):
    """Mirror-sensitive channels must be exercised, not pass on zero alone."""
    gid = 8404
    # The smoke fit selected only even torsion channels.  Use the paper schema
    # here so this test exercises actual selected odd channels with nonzero mean.
    descriptor = FrozenDescriptor.load(FIXTURES.parents[1] / "artifacts" / "frozen" / "descriptor_schema.json")
    reference = descriptor.evaluate(molecules[gid]).values
    odd_values = [v for k, v in reference.items() if mirror_sign(k) == -1]
    assert odd_values and max(abs(v) for v in odd_values) > 1e-8
    transformed, audit = molecules[gid].deform("mirror")
    assert audit["valid"]
    reflected = descriptor.evaluate(transformed).values
    x = descriptor.project(reference, standardize=False)
    signs = np.asarray([mirror_sign(name) for name in descriptor.names])
    assert np.any((signs == -1) & (np.abs(x) > 1e-8))
    assert np.any((signs == -1) & (np.abs(descriptor.mean) > 1e-8))
    expected = (signs * x - descriptor.mean) / descriptor.scale
    actual = descriptor.project(reflected, standardize=True)
    # Centered odd channels obey an affine reflection rule.  They generally do
    # not obey z(mirror) == -z(original), because the saved mean is nonzero.
    raw_allowed = 1e-10 + 1e-10 * np.maximum(np.abs(signs * x), np.abs(descriptor.project(reflected)))
    assert np.all(np.abs(actual - expected) <= raw_allowed / descriptor.scale)


@pytest.mark.parametrize("gid", GDB_IDS)
def test_exact_coordinate_and_ensemble_serialization(gid, molecules):
    molecule = molecules[gid]
    restored = Molecule.from_dict(molecule.to_dict())
    assert restored.input_hash == molecule.input_hash
    assert len(restored.members) == len(molecule.members)
    np.testing.assert_array_equal(restored.coordinates, molecule.coordinates)
    assert not restored.coordinates.flags.writeable
    if gid == 271:
        assert len(restored.members) == 2


def test_frozen_schema_roundtrip_and_tamper_detection(tmp_path, descriptor):
    path = tmp_path / "schema.json"
    descriptor.save(path)
    restored = FrozenDescriptor.load(path)
    assert restored.names == descriptor.names
    assert restored.basis == descriptor.basis
    assert restored.schema_hash == descriptor.schema_hash
    np.testing.assert_array_equal(restored.mean, descriptor.mean)
    np.testing.assert_array_equal(restored.scale, descriptor.scale)
    damaged = json.loads(path.read_text(encoding="utf-8"))
    damaged["mean"][0] += 1.0
    with pytest.raises(ValueError, match="hash"):
        FrozenDescriptor.from_dict(damaged)


def test_nine_groups_partition_and_shared_consumers(molecules, evaluated, descriptor):
    all_columns = [i for group in GROUPS for i in descriptor.groups[group]]
    assert sorted(all_columns) == list(range(len(descriptor.names)))
    assert all(descriptor.groups[group] for group in GROUPS)
    molecule, raw = molecules[8404], evaluated[8404]
    x, _ = descriptor.consumer(molecule, kind="prediction", evaluated=raw)
    stress, _ = descriptor.consumer(molecule, kind="stress", evaluated=raw)
    np.testing.assert_array_equal(stress, x)
    for group in GROUPS:
        keep = np.ones(len(x), dtype=bool)
        keep[list(descriptor.groups[group])] = False
        removed, _ = descriptor.consumer(molecule, kind="removal", drop_group=group, evaluated=raw)
        np.testing.assert_array_equal(removed, x[keep])
    changed, _ = molecule.deform("translation")
    with pytest.raises(ValueError):
        descriptor.consumer(changed, evaluated=raw)


def test_unseen_features_do_not_change_fixed_columns(evaluated, descriptor):
    raw = dict(evaluated[8404].values)
    initial = descriptor.vocabulary_diagnostics(raw)
    changed = {**raw, "base_even::new_unseen_test_channel": 3.0}
    diagnostics = descriptor.vocabulary_diagnostics(changed)
    assert diagnostics["n_unseen_active"] == initial["n_unseen_active"] + 1
    assert "base_even::new_unseen_test_channel" in diagnostics["unseen_active_names"]
    np.testing.assert_array_equal(descriptor.project(changed), descriptor.project(raw))


def test_training_only_selection_and_scaling(descriptor):
    """Use synthetic raw rows to isolate selection and scaling, not chemistry."""
    spec = make_dataset_spec()
    ids = spec["splits_by_gdb_id"]["train"][:16]
    rows = {
        gid: {
            name: value
            for j, group in enumerate(GROUPS)
            for name, value in (
                (group + "::vary", float((k + 1) ** (1 + j % 3))),
                (group + "::constant", 1.0),
            )
        }
        for k, gid in enumerate(ids)
    }
    fitted = FrozenDescriptor.fit_from_cache(
        ids, rows.__getitem__, descriptor.basis, spec["dataset_spec_sha256"], mode="smoke"
    )
    assert len(fitted.names) == len(GROUPS)
    assert all(name.endswith("::vary") for name in fitted.names)
    z = np.vstack([fitted.project(rows[gid], standardize=True) for gid in ids])
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-14)
    forbidden_ids = [spec["splits_by_gdb_id"]["test"][0]]
    with pytest.raises(ValueError):
        FrozenDescriptor.fit_from_cache(
            forbidden_ids, lambda _: {}, descriptor.basis, spec["dataset_spec_sha256"], mode="smoke"
        )
