"""Small, explicit API around the unchanged scientific implementation.

This release implements the QM9 study contract. Records contain genuine QM9
identifiers, explicit H/C/N/O/F atoms, coordinates in angstrom, and the two
published SMILES fields. See docs/REPRODUCIBILITY.md for the input policy.
"""
from gima3d_fixed.descriptor import FrozenDescriptor, GROUPS
from gima3d_fixed.molecule import Molecule


def load_descriptor(path):
    """Load a hash-checked, training-fitted schema without fitting it again."""
    return FrozenDescriptor.load(path)


def from_qm9_record(record):
    """Return (Molecule, assignment audit) using the original QM9 input policy."""
    return Molecule.from_record(record)


def featurize(molecule, descriptor, *, standardize=False, drop_group=None):
    """Return a vector and vocabulary diagnostics using one fixed feature map."""
    evaluation = descriptor.evaluate(molecule)
    vector = descriptor.project(evaluation.values, standardize=standardize, drop_group=drop_group)
    return vector, descriptor.vocabulary_diagnostics(evaluation.values)
