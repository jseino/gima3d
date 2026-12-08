"""Read the exact original paper input with the current GIMA implementation.

The original 109 files remain immutable historical evidence. This adapter
verifies that evidence first, then builds current GIMA objects in memory from
the saved graph labels and double-precision coordinates. It does not refit a
descriptor, reassign bonds, regenerate a matrix, or claim a new validation run.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import platform

INPUT_KINDS = ("native", "historical-paper")
VERSION = "GIMA3D_HistoricalPaperInput_v1"


def input_kind(config=None):
    value = (config or {}).get("input_kind", "native")
    if value not in INPUT_KINDS:
        raise ValueError("input_kind must be 'native' or 'historical-paper'.")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def historical_input_contract(repository_root=None):
    """Return the original source identity, checked against trusted metadata."""
    from .historical import load_historical_validator
    from .resources import repository_root as resolve_root
    validator = load_historical_validator(repository_root)
    root = resolve_root(repository_root) / "provenance/historical/frozen"
    values = {}
    for name in ("validation_summary.json", "protocol.json"):
        path = root / name
        if _sha(path) != validator.HASHES[name]:
            raise ValueError("Trusted original paper metadata changed: " + name)
        values[name] = json.loads(path.read_bytes())
    summary = values["validation_summary.json"]
    source = {name: summary[name] for name in
              ("protocol_hash", "schema_hash", "dataset_hash", "feature_matrix_sha256")}
    if (_digest(values["protocol.json"]) != source["protocol_hash"]
            or source["feature_matrix_sha256"] != validator.HASHES[validator.MATRIX]):
        raise ValueError("The original paper source contract is inconsistent.")
    return source


def expected_input_contract(config=None, repository_root=None):
    """Select an explicit source contract; a failed native check never falls back."""
    if input_kind(config) == "historical-paper":
        return historical_input_contract(repository_root)
    from .reference import expected_source_results
    return expected_source_results()


def current_source_hashes():
    """Bind current descriptor, training, and input-adapter code to new runs."""
    root = Path(__file__).resolve().parents[1]
    paths = [path for folder in ("gima3d_next", "gima3d_fixed")
             for path in sorted((root / folder).glob("*"))
             if path.suffix in (".py", ".txt")]
    paths += [root / "gima3d" / name for name in
              ("paper_input.py", "historical.py", "input_validation.py", "reference.py", "resources.py")]
    return {str(path.relative_to(root)): _sha(path) for path in paths}


def execution_provenance():
    import numpy as np
    import networkx
    from rdkit import rdBase
    return {"adapter_version": VERSION,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                        "rdkit": rdBase.rdkitVersion, "networkx": networkx.__version__},
            "source_hashes": current_source_hashes()}


def verify_paper_input(input_dir, repository_root=None):
    """Strict original-file verification; no current-protocol substitution."""
    from .historical import verify_historical_input
    result = verify_historical_input(input_dir, repository_root)
    if result["n_files"] != 109 or result["matrix_shape"] != [10000, 2756]:
        raise ValueError("The complete original paper input is required.")
    return result


def load_runtime_descriptor(schema, repository_root=None):
    """Construct a GIMA descriptor while preserving the source schema separately."""
    from .historical import migrate_descriptor_schema
    from .reference import PAPER_SCHEMA_HASH
    from gima3d_fixed.descriptor import FrozenDescriptor
    source = historical_input_contract(repository_root)
    if schema.get("schema_hash") != source["schema_hash"]:
        raise ValueError("The historical descriptor is not the original paper schema.")
    adapted = migrate_descriptor_schema(schema, repository_root)
    descriptor = FrozenDescriptor.from_dict(adapted)
    if descriptor.schema_hash != PAPER_SCHEMA_HASH:
        raise ValueError("The runtime descriptor does not retain the fixed paper definition.")
    return descriptor


def adapt_molecule(value, repository_root=None, *, versions=None):
    """Validate historical serialization and instantiate current GIMA classes.

    All assignment candidates, labels and float64 coordinates are preserved.
    The source identity is checked before calculating new namespace identities.
    """
    from .historical import identity_versions, historical_molecule_identity
    from gima3d_fixed.common_input import CommonStructure
    from gima3d_fixed.molecule import Molecule, WEIGHT_RULE
    from rdkit import Chem
    versions = identity_versions(repository_root) if versions is None else versions
    allowed = {"schema", "version", "gdb_id", "elements", "xyz", "weight_rule",
               "n_assignments", "members", "input_hash", "serialization_sha256"}
    if not isinstance(value, dict) or set(value) != allowed:
        raise ValueError("Historical molecule serialization fields are invalid.")
    if (value["schema"] != versions["molecule"]["SERIALIZATION_SCHEMA"]
            or value["version"] != versions["molecule"]["VERSION"]
            or value["weight_rule"] != versions["molecule"]["WEIGHT_RULE"]
            or value["weight_rule"] != WEIGHT_RULE):
        raise ValueError("Historical molecule schema or averaging rule is invalid.")
    if _digest({k: v for k, v in value.items() if k != "serialization_sha256"}) != value["serialization_sha256"]:
        raise ValueError("Historical molecule serialization SHA256 does not match.")
    if (not isinstance(value["members"], list) or not value["members"]
            or len(value["members"]) != value["n_assignments"]):
        raise ValueError("Historical assignment candidates are incomplete.")
    members = []
    for row in value["members"]:
        if set(row) != {"labels", "mol_binary_b64", "graph_hash", "input_hash"}:
            raise ValueError("Historical assignment fields are invalid.")
        expected = _digest({"gdb_id": value["gdb_id"], "graph": row["labels"],
                            "coordinates": value["xyz"],
                            "version": versions["common_input"]["VERSION"]})
        if expected != row["input_hash"] or _digest(row["labels"]) != row["graph_hash"]:
            raise ValueError("Historical assignment input or graph SHA256 does not match.")
        mol = Chem.Mol(base64.b64decode(row["mol_binary_b64"], validate=True))
        member = CommonStructure.from_mol(value["gdb_id"], mol, value["elements"], value["xyz"])
        if member.labels != row["labels"] or member.graph_hash != row["graph_hash"]:
            raise ValueError("Historical binary graph does not match its saved labels.")
        members.append(member)
    result = Molecule(tuple(members))
    if historical_molecule_identity(result.to_dict(), versions) != value["input_hash"]:
        raise ValueError("The runtime molecule does not map back to the original identity.")
    return result


def read_historical_inputs(input_dir, gdb_ids, expected_context=None, repository_root=None):
    """Read verified original chunks and return derived runtime payloads in memory."""
    from .historical import identity_versions
    root = Path(input_dir).expanduser().resolve()
    verified = verify_paper_input(root, repository_root)
    relative = "checkpoints/inputs/manifest.json"
    manifest_bytes = (root / relative).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != verified["files_sha256"][relative]:
        raise ValueError("Historical input manifest changed during loading.")
    manifest = json.loads(manifest_bytes)
    if expected_context is not None and manifest["context"] != expected_context:
        raise ValueError("Historical checkpoint context differs from the verified input.")
    ids = manifest["gdb_ids"]
    wanted = list(gdb_ids)
    if len(wanted) != len(set(wanted)) or not set(wanted).issubset(ids):
        raise ValueError("Requested historical molecule IDs are invalid.")
    positions = {gid: index for index, gid in enumerate(ids)}
    size = manifest["chunk_size"]
    chunks = sorted({positions[gid] // size for gid in wanted})
    requested = set(wanted)
    versions = identity_versions(repository_root)
    result = {}
    for index in chunks:
        relative = f"checkpoints/inputs/chunk_{index:06d}.json.gz"
        data = (root / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != verified["files_sha256"][relative]:
            raise ValueError("Historical input chunk changed during loading: " + relative)
        chunk = json.loads(gzip.decompress(data))
        for row in chunk["records"]:
            gid = row["gdb_id"]
            if gid not in requested:
                continue
            source = row["payload"]
            molecule = adapt_molecule(source["molecule"], repository_root, versions=versions)
            current = molecule.to_dict()
            payload = deepcopy(source)
            payload["historical_source"] = {
                "adapter_version": VERSION, "payload_sha256": row["sha256"],
                "input_hash": source["molecule"]["input_hash"],
                "serialization_sha256": source["molecule"]["serialization_sha256"],
                "audit": deepcopy(source["audit"]),
                "in_memory_only": True, "bond_assignment_performed": False}
            payload["molecule"] = current
            payload["audit"] = {**deepcopy(source["audit"]), "input_hash": molecule.input_hash,
                                "member_input_hashes": sorted(s.input_hash for s in molecule.members),
                                "in_memory_adapter": VERSION}
            result[gid] = payload
    if set(result) != requested:
        raise ValueError("Requested historical molecules are incomplete.")
    original_ids = [[gid, result[gid]["historical_source"]["input_hash"]] for gid in wanted]
    runtime_ids = [[gid, result[gid]["molecule"]["input_hash"]] for gid in wanted]
    return result, {"manifest_sha256": verified["files_sha256"]["checkpoints/inputs/manifest.json"],
                    "identity_sha256": manifest["identity_sha256"],
                    "chunks_read": len(chunks), "records_loaded": len(result),
                    "input_kind": "historical-paper", "adapter_version": VERSION,
                    "original_molecule_identities_sha256": _digest(original_ids),
                    "runtime_molecule_identities_sha256": _digest(runtime_ids),
                    "source_files_modified": False, "bond_assignment_performed": False}


def adapter_receipt(verified, schema, descriptor):
    """Record source evidence and current execution without relabelling either."""
    from .historical import SOURCE_ARCHIVE_SHA256
    return {"kind": "historical-paper", "adapter_version": VERSION,
            "source_schema_hash": schema["schema_hash"],
            "runtime_schema_hash": descriptor.schema_hash,
            "original_source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "original_files_sha256": dict(verified["files_sha256"]),
            "original_ordered_molecule_identity_sha256": verified["ordered_molecule_identity_sha256"],
            "current_execution": execution_provenance(),
            "source_files_modified": False, "descriptor_refitted": False,
            "descriptor_matrix_recomputed": False, "geometric_validation_rerun": False,
            "scope": "Verified original paper data consumed by current GIMA code; object adaptation is in memory only."}
