"""Portable entry points for GIMA-3D and its original paper workflows."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys

from . import __version__
from .resources import repository_root


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_source(root):
    root = repository_root(root)
    manifest = json.loads((root / "provenance/source_manifest.json").read_text())
    checks = []
    for row in manifest["current_code"]:
        path = root / row["path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        checks.append({"path": row["path"], "matches": actual == row["sha256"]})
    return {"status": "passed" if all(row["matches"] for row in checks) else "failed",
            "checked_modules": len(checks), "release": manifest["release"], "checks": checks}


def doctor(training=False, comparison=False):
    required = {"numpy": "2.3.5", "rdkit": "2026.9.2", "networkx": "3.7"}
    if training:
        required.update({"torch": "2.9.1", "scikit-learn": "1.8.0", "xgboost": "2.1.4"})
    if comparison:
        required.update({"dscribe": "2.1.2", "ase": "3.25.0"})
    checks = {}
    for name, expected in required.items():
        try:
            observed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            observed = None
        checks[name] = {"required": expected, "observed": observed,
                        "matches": observed is not None and observed.split("+")[0] == expected}
    return {"status": "passed" if all(x["matches"] for x in checks.values()) else "failed",
            "gima3d": __version__, "python": platform.python_version(), "packages": checks,
            "recorded_descriptor_python": "3.13.18", "recorded_training_python": "3.13.16",
            "note": "Package versions are checked here; functional tests and GPU behavior are separate checks."}


def parser():
    p = argparse.ArgumentParser(description="GIMA-3D reference implementation and reproducibility tools")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    def root_arg(q):
        q.add_argument("--repository-root", type=Path, help="Extracted source release (normally detected automatically)")
    q = sub.add_parser("doctor", help="Check installed core or training package versions")
    q.add_argument("--training", action="store_true")
    q.add_argument("--comparison", action="store_true")
    q = sub.add_parser("verify-source", help="Check the current GIMA release source against its recorded hashes")
    root_arg(q)
    q = sub.add_parser("describe", help="Describe a frozen descriptor and its nine groups")
    q.add_argument("--schema", type=Path)
    root_arg(q)
    q = sub.add_parser("demo", help="Run the offline four-molecule QM9 example")
    q.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    q.add_argument("--schema", type=Path)
    root_arg(q)
    q = sub.add_parser("prepare", help="Fit, compute and validate GIMA descriptors with resumable checkpoints")
    q.add_argument("--mode", choices=["smoke", "paper"], default="smoke")
    q.add_argument("--archive", type=Path)
    q.add_argument("--output-root", type=Path, required=True)
    q.add_argument("--scratch-root", type=Path, required=True)
    q = sub.add_parser("verify-input", help="Verify completed native GIMA paper inputs without modifying them")
    q.add_argument("--input-dir", type=Path, required=True)
    q.add_argument("--input-kind", choices=["native", "historical-paper"], default="native",
                   help="Use historical-paper for the preserved original study input")
    root_arg(q)
    q = sub.add_parser("export-input", help="Create a verified portable archive from a native GIMA input folder")
    q.add_argument("--input-dir", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--input-kind", choices=["native", "historical-paper"], default="native")
    root_arg(q)
    q = sub.add_parser("rebuild-input", help="Refit and validate all paper inputs from official QM9 in the current GIMA environment")
    q.add_argument("--archive", type=Path, required=True)
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--scratch-root", type=Path, required=True)
    root_arg(q)
    q = sub.add_parser("reaggregate", help="Recompute published tables from the included result records")
    q.add_argument("--output-dir", type=Path, default=Path("outputs/reaggregation"))
    q.add_argument("--figures", action="store_true")
    root_arg(q)
    q = sub.add_parser("train", help="Run the original prediction, group-removal and structural-response workflow")
    q.add_argument("--stage", choices=["preflight", "prediction", "ablation", "stress", "report"], required=True)
    for name in ("input-dir", "output-root", "local-root", "config"):
        q.add_argument("--" + name, type=Path, required=True)
    q.add_argument("--targets", nargs="+")
    q.add_argument("--input-kind", choices=["native", "historical-paper"],
                   help="Override the configuration's input_kind; defaults to its value or native")
    q = sub.add_parser("compare", help="Run one original fixed-length comparator")
    q.add_argument("--stage", choices=["preflight", "features", "train", "verify"], required=True)
    q.add_argument("--method", choices=["SOAP", "MBTR", "HDAD", "MBDF", "RDKit-All", "RDKit-FP+2D"], required=True)
    for name in ("input-dir", "output-root", "local-root", "config"):
        q.add_argument("--" + name, type=Path, required=True)
    q.add_argument("--input-kind", choices=["native", "historical-paper"],
                   help="Override the configuration's input_kind; defaults to its value or native")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "doctor":
            result = doctor(args.training, args.comparison)
        elif args.command == "verify-source":
            result = verify_source(args.repository_root)
        elif args.command == "describe":
            from .api import load_descriptor
            schema = args.schema or repository_root(args.repository_root) / "artifacts/frozen/descriptor_schema.json"
            d = load_descriptor(schema)
            result = {"mode": d.mode, "n_features": len(d.names), "groups": {k: len(v) for k, v in d.groups.items()},
                      "schema_hash": d.schema_hash, "n_training_molecules": len(d.train_ids),
                      "n_calibration_molecules": len(d.calibration_ids)}
        elif args.command == "demo":
            root = repository_root(args.repository_root)
            demo_args = ["--output-dir", str(args.output_dir)]
            if args.schema:
                demo_args += ["--schema", str(args.schema)]
            _module(root / "examples/demo.py", "gima3d_offline_demo").main(demo_args)
            return 0
        elif args.command == "prepare":
            check = doctor()
            if check["status"] != "passed":
                raise ValueError("Core dependencies differ from the recorded versions; run gima3d doctor.")
            from gima3d_fixed.pipeline import run
            run(args.output_root, args.scratch_root, mode=args.mode, archive=args.archive)
            return 0
        elif args.command in {"verify-input", "export-input", "rebuild-input"}:
            from . import frozen
            if args.command in {"verify-input", "export-input"} and args.input_kind == "historical-paper":
                from .historical import verify_historical_input, export_historical_input
                if args.command == "verify-input":
                    result = verify_historical_input(args.input_dir, repository_root=args.repository_root)
                else:
                    result = export_historical_input(args.input_dir, args.output, repository_root=args.repository_root)
            elif args.command == "verify-input":
                result = frozen.verify_input(args.input_dir, repository_root=args.repository_root)
            elif args.command == "export-input":
                result = frozen.export_input(args.input_dir, args.output, repository_root=args.repository_root)
            else:
                result = frozen.rebuild_input(args.archive, args.output_dir, args.scratch_root,
                                             repository_root=args.repository_root)
        elif args.command == "reaggregate":
            from .reanalysis import reaggregate
            result = reaggregate(args.output_dir, figures=args.figures, repository_root=args.repository_root)
        elif args.command == "train":
            from gima3d_next.run import execute
            cfg = json.loads(args.config.read_text())
            if args.input_kind is not None:
                cfg["input_kind"] = args.input_kind
            run_dir = execute(args.stage, args.input_dir, args.output_root, args.local_root, cfg, args.targets)
            result = {"status": "passed", "stage": args.stage, "run_directory": str(run_dir)}
        else:
            from gima3d_external_run import execute
            cfg = json.loads(args.config.read_text())
            if args.input_kind is not None:
                cfg["input_kind"] = args.input_kind
            execute(args.stage, args.method, args.input_dir, args.output_root, args.local_root, cfg, "")
            return 0
        _print(result)
        return 0 if result.get("status", "passed") in {"passed", "verified", "exported"} else 2
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        p.exit(2, f"GIMA-3D: {type(exc).__name__}: {exc}\n")
