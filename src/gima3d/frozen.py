"""現行GIMA形式の全件検証済み入力を照合・書き出し・原データから再構築する。"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_input(input_dir, repository_root=None):
    """原データから生成した現行GIMA入力を読み取り専用で検査する。"""
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GIMA input directory does not exist: {root}")
    from .input_validation import verify_native_input
    return verify_native_input(root, repository_root=repository_root)


def export_input(input_dir, output, repository_root=None):
    """検証済み入力をSHA256一覧付きZIPへ出力する。原本・既存出力は保持する。"""
    source = Path(input_dir).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output == source or source in output.parents:
        raise ValueError("The export path must be outside the read-only input directory.")
    if output.exists():
        raise FileExistsError(f"The export destination already exists: {output}")
    verified = verify_input(source, repository_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".gima3d-input-", suffix=".zip", dir=output.parent)
    os.close(fd)
    partial = Path(name)
    manifest = {"schema": "gima3d_native_input_export_v2",
                "source_results": verified["source_results"],
                "matrix_shape": verified["matrix_shape"],
                "ordered_molecule_identity_sha256": verified["ordered_molecule_identity_sha256"],
                "files_sha256": verified["files_sha256"]}
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for relative in verified["files_sha256"]:
                archive.write(source / relative, relative)
            archive.writestr("MANIFEST_SHA256.json", json.dumps(manifest, indent=2) + "\n")
        with zipfile.ZipFile(partial) as archive:
            for relative, expected in verified["files_sha256"].items():
                h = hashlib.sha256()
                with archive.open(relative) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != expected:
                    raise ValueError(f"Input changed during export: {relative}")
        os.link(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    return {"status": "exported", "output": str(output),
            "n_input_files": len(verified["files_sha256"]), "zip_sha256": _sha256(output),
            "size_bytes": output.stat().st_size, "matrix_shape": verified["matrix_shape"]}


def rebuild_input(archive, output_dir, scratch_root, repository_root=None):
    """新しいGIMA実行として全件を再fit・計算・検証する。

    現在の環境に対応する実行記録を生成する。過去の検証報告を今回の
    報告へコピーしない。出力はoutput_dir内の実行IDフォルダ。
    中断後はprepareを同じoutput-rootで実行してcheckpointから再開する。
    """
    from .cli import doctor, verify_source
    from .resources import repository_root as resolve_repository
    from gima3d_fixed.pipeline import run
    from gima3d_fixed.public_data import obtain_archive
    output = Path(output_dir).expanduser().resolve()
    scratch = Path(scratch_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Reconstruction requires a new output directory: {output}")
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise ValueError("Reconstruction output and scratch directories must be independent.")
    repo = resolve_repository(repository_root)
    if doctor()["status"] != "passed" or verify_source(repo)["status"] != "passed":
        raise RuntimeError("Current GIMA source or recorded numerical dependencies do not match.")
    verified_archive = obtain_archive(scratch / "archive_check", archive=Path(archive))
    report, run_dir = run(output, scratch, mode="paper", archive=verified_archive)
    verified = verify_input(run_dir, repo)
    return {"status": "verified", "operation": "rebuild_native_gima_input_with_full_refit_and_validation",
            "run_dir": str(run_dir), "descriptor_refitted": True, "geometric_validation_rerun": True,
            "n_molecules_completed": report["n_validated"], "matrix_sha256": verified["matrix_sha256"]}
