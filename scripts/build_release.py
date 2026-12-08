"""Build a source-release ZIP and SHA256 manifest from the explicit project tree."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT_FILES = {"README.md", "README_JA.md", "LICENSE", "CITATION.cff", "CHANGELOG.md",
              "pyproject.toml", "setup.py", "MANIFEST.in", ".gitignore", ".gitattributes"}
ROOT_DIRS = {"src", "configs", "docs", "examples", "tests", "scripts", "provenance", "artifacts", "verification", ".github"}
EXCLUDED = {"__pycache__", ".pytest_cache", ".git", "build", "dist", ".venv"}


def release_files(root):
    files = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if relative.parts[0] not in ROOT_DIRS and relative.as_posix() not in ROOT_FILES:
            continue
        if any(part in EXCLUDED or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.name.startswith("category-bins-") or path.name == ".DS_Store":
            continue
        if path.suffix in {".pyc", ".pyo", ".partial"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Source releases must contain ordinary files, not symlinks: {relative}")
        if path.is_file():
            files.append(path)
    return sorted(files)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    root, output = a.root.resolve(), a.output.resolve()
    if output.is_relative_to(root):
        p.error("Choose an output path outside the source tree.")
    if output.exists():
        p.error("The output already exists; choose a new release filename.")
    files = release_files(root)
    manifest = root / "MANIFEST_SHA256.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "size_bytes", "sha256"])
        for path in files:
            writer.writerow([path.relative_to(root).as_posix(), path.stat().st_size,
                             hashlib.sha256(path.read_bytes()).hexdigest()])
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in [*files, manifest]:
            info = zipfile.ZipInfo("gima3d/" + path.relative_to(root).as_posix(), (2026, 12, 8, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed.")
    print(json.dumps({"status": "passed", "files_in_archive": len(files) + 1,
                      "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
