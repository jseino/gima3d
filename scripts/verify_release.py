"""Check every file recorded in the release manifest (standard library only)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args(argv)
    root = args.root.resolve()
    errors = []
    with (root / "MANIFEST_SHA256.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        relative = Path(row["path"])
        target = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(root):
            errors.append({"path": row["path"], "error": "unsafe path"})
            continue
        if not target.is_file():
            errors.append({"path": row["path"], "error": "missing"})
            continue
        with target.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != row["sha256"] or target.stat().st_size != int(row["size_bytes"]):
            errors.append({"path": row["path"], "error": "content changed"})
    print(json.dumps({"status": "passed" if not errors else "failed", "checked_files": len(rows), "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
