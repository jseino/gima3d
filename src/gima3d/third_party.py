"""Import and verify the author-supplied HDAD histogram bins.

Only the 186 files named in the bundled provenance record are installed.  The
remaining contents of the author's archive are neither extracted nor loaded.
All hashes and destination conflicts are checked before the first file is
written.  Existing files are never replaced.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Iterable
import zipfile


DEFAULT_DESTINATION = Path(__file__).resolve().parents[1] / "vendor" / "hdad_faber2017"
DEFAULT_MANIFEST = DEFAULT_DESTINATION / "PROVENANCE.json"
EXPECTED_BIN_COUNT = 186
MAX_BIN_BYTES = 1024 * 1024


class ThirdPartyError(ValueError):
    """An input, provenance record, or destination failed verification."""


@dataclass(frozen=True)
class BinRecord:
    name: str
    archive_path: str
    sha256: str
    size: int


def _safe_relative_name(value: str, *, is_directory: bool = False) -> str:
    """Reject ambiguous and platform-dependent archive paths."""
    if not isinstance(value, str) or not value:
        raise ThirdPartyError("An archive path is empty or is not a string.")
    path = value[:-1] if is_directory and value.endswith("/") else value
    if (not path or "\\" in path or ":" in path
            or any(ord(char) < 32 or ord(char) == 127 for char in path)):
        raise ThirdPartyError(f"Unsafe archive path: {value!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ThirdPartyError(f"Unsafe archive path: {value!r}")
    if PurePosixPath(path).is_absolute():
        raise ThirdPartyError(f"Absolute archive path: {value!r}")
    return path


def _valid_bin_name(name: str) -> bool:
    match = re.fullmatch(r"category-bins-(dist|ang|dihed)-([A-Z][a-z]?(?:-[A-Z][a-z]?)+)", name)
    if not match:
        return False
    count = {"dist": 2, "ang": 3, "dihed": 4}[match.group(1)]
    return len(match.group(2).split("-")) == count


def load_provenance(manifest: str | Path = DEFAULT_MANIFEST) -> dict[str, BinRecord]:
    """Read the pinned file identities, rejecting malformed manifests."""
    document = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("files"), list):
        raise ThirdPartyError("The provenance record must contain a 'files' list.")
    records: dict[str, BinRecord] = {}
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    for entry in document["files"]:
        if not isinstance(entry, dict):
            raise ThirdPartyError("A provenance file entry is not an object.")
        name = _safe_relative_name(entry.get("name"))
        archive_path = _safe_relative_name(entry.get("archive_path"))
        if "/" in name or PurePosixPath(archive_path).name != name:
            raise ThirdPartyError(f"Inconsistent provenance path for {name!r}.")
        if name in seen_names or archive_path in seen_paths:
            raise ThirdPartyError(f"Duplicate provenance entry: {name}")
        seen_names.add(name)
        seen_paths.add(archive_path)
        if not name.startswith("category-bins-"):
            continue
        digest, size = entry.get("sha256"), entry.get("bytes")
        if not _valid_bin_name(name):
            raise ThirdPartyError(f"Invalid HDAD bin name: {name!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ThirdPartyError(f"Invalid SHA256 for {name}.")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_BIN_BYTES:
            raise ThirdPartyError(f"Invalid expected byte count for {name}.")
        records[name] = BinRecord(name, archive_path, digest, size)
    if len(records) != EXPECTED_BIN_COUNT:
        raise ThirdPartyError(
            f"Expected {EXPECTED_BIN_COUNT} HDAD bins in provenance; found {len(records)}."
        )
    return records


def _check_payload(data: bytes, record: BinRecord) -> None:
    if len(data) != record.size:
        raise ThirdPartyError(f"Byte count mismatch for {record.name}.")
    if hashlib.sha256(data).hexdigest() != record.sha256:
        raise ThirdPartyError(f"SHA256 mismatch for {record.name}.")


def _read_checked_file(path: Path, record: BinRecord) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ThirdPartyError(f"Expected a regular file: {path}")
    with path.open("rb") as handle:
        data = handle.read(record.size + 1)
    _check_payload(data, record)
    return data


def _payloads_from_archive(path: Path, records: dict[str, BinRecord]) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    selected: dict[str, zipfile.ZipInfo] = {}
    with zipfile.ZipFile(path) as archive:
        seen: set[str] = set()
        for info in archive.infolist():
            # Inspect every member's path, even when its contents are not used.
            member = _safe_relative_name(info.filename, is_directory=info.is_dir())
            if member in seen:
                raise ThirdPartyError(f"Duplicate ZIP member: {member}")
            seen.add(member)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ThirdPartyError(f"ZIP links or special files are not accepted: {member}")
            if info.is_dir():
                continue
            name = PurePosixPath(member).name
            if not name.startswith("category-bins-"):
                continue
            if name not in records:
                raise ThirdPartyError(f"Unlisted HDAD bin in archive: {name}")
            record = records[name]
            if member not in (record.archive_path, record.name):
                raise ThirdPartyError(f"Unexpected location for HDAD bin: {member}")
            if name in selected:
                raise ThirdPartyError(f"Ambiguous duplicate HDAD bin: {name}")
            if info.flag_bits & 1:
                raise ThirdPartyError(f"Encrypted HDAD bins are not accepted: {name}")
            if info.file_size != record.size:
                raise ThirdPartyError(f"ZIP byte count mismatch for {name}.")
            selected[name] = info
        missing = sorted(set(records) - set(selected))
        if missing:
            raise ThirdPartyError(f"Archive is missing {len(missing)} HDAD bins; first: {missing[0]}")
        for name, record in records.items():
            with archive.open(selected[name]) as handle:
                data = handle.read(record.size + 1)
            _check_payload(data, record)
            payloads[name] = data
    return payloads


def _assert_no_symlink_ancestors(path: Path) -> None:
    # Check the lexical path before resolving it: resolve() would hide links.
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise ThirdPartyError(f"Symbolic-link paths are not accepted: {candidate}")


def _payloads_from_directory(path: Path, records: dict[str, BinRecord]) -> dict[str, bytes]:
    path = path.absolute()
    _assert_no_symlink_ancestors(path)
    if not path.is_dir():
        raise ThirdPartyError(f"Source directory does not exist: {path}")
    selected: dict[str, Path] = {}
    for current, directories, files in os.walk(path, followlinks=False):
        for name in [*directories, *files]:
            item = Path(current) / name
            relative = item.relative_to(path).as_posix()
            _safe_relative_name(relative)
            if item.is_symlink():
                raise ThirdPartyError(f"Source links are not accepted: {relative}")
            if name in directories:
                continue
            if not item.is_file():
                raise ThirdPartyError(f"Source special files are not accepted: {relative}")
            if not name.startswith("category-bins-"):
                continue
            if name not in records:
                raise ThirdPartyError(f"Unlisted HDAD bin in source directory: {relative}")
            if relative not in (records[name].archive_path, name):
                raise ThirdPartyError(f"Unexpected location for HDAD bin: {relative}")
            if name in selected:
                raise ThirdPartyError(f"Ambiguous duplicate HDAD bin: {name}")
            selected[name] = item
    missing = sorted(set(records) - set(selected))
    if missing:
        raise ThirdPartyError(f"Directory is missing {len(missing)} HDAD bins; first: {missing[0]}")
    return {name: _read_checked_file(selected[name], record) for name, record in records.items()}


def _destination_status(destination: Path, records: dict[str, BinRecord]) -> tuple[list[str], list[str]]:
    _assert_no_symlink_ancestors(destination)
    if destination.exists() and not destination.is_dir():
        raise ThirdPartyError(f"Destination is not a directory: {destination}")
    if destination.exists():
        for item in destination.glob("category-bins-*"):
            if item.name not in records:
                raise ThirdPartyError(f"Unlisted HDAD bin already in destination: {item.name}")
    existing, missing = [], []
    for name, record in records.items():
        target = destination / name
        if target.exists() or target.is_symlink():
            try:
                _read_checked_file(target, record)
            except ThirdPartyError as exc:
                raise ThirdPartyError(f"Existing destination file will not be replaced: {target}. {exc}") from exc
            existing.append(name)
        else:
            missing.append(name)
    return existing, missing


def verify_hdad(*, destination: str | Path = DEFAULT_DESTINATION,
                manifest: str | Path = DEFAULT_MANIFEST) -> dict:
    """Verify all installed bins against the bundled author's file identities."""
    records = load_provenance(manifest)
    destination = Path(destination).absolute()
    existing, missing = _destination_status(destination, records)
    if missing:
        raise ThirdPartyError(f"Destination is missing {len(missing)} HDAD bins; first: {missing[0]}")
    return {"status": "verified", "verified_files": len(existing), "destination": str(destination)}


def install_hdad(*, archive: str | Path | None = None,
                 directory: str | Path | None = None,
                 destination: str | Path = DEFAULT_DESTINATION,
                 manifest: str | Path = DEFAULT_MANIFEST,
                 dry_run: bool = False) -> dict:
    """Validate and copy HDAD bins without overwriting any destination file.

    ``manifest`` is an API parameter for verification fixtures and relocations;
    the command line always uses the provenance distributed with this package.
    A dry run performs the same source/hash/conflict checks without writing.
    """
    if (archive is None) == (directory is None):
        raise ThirdPartyError("Specify exactly one of archive or directory.")
    records = load_provenance(manifest)
    destination = Path(destination).absolute()
    payloads = (_payloads_from_archive(Path(archive), records) if archive is not None
                else _payloads_from_directory(Path(directory), records))
    existing, missing = _destination_status(destination, records)
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_ancestors(destination)
        created: list[Path] = []
        try:
            for name in missing:
                target = destination / name
                # Exclusive creation also refuses a destination introduced
                # after the preflight checks.  Never use extractall/replace.
                with target.open("xb") as handle:
                    created.append(target)
                    handle.write(payloads[name])
                    handle.flush()
                    os.fsync(handle.fileno())
        except Exception:
            # Roll back only files created by this invocation.
            for target in created:
                target.unlink(missing_ok=True)
            raise
    return {"status": "dry_run" if dry_run else "installed",
            "verified_source_files": len(payloads),
            "existing_matching_files": len(existing),
            "files_to_install" if dry_run else "installed_files": len(missing),
            "destination": str(destination)}


def main(args: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--archive", type=Path, help="Author's Supplementary Materials ZIP archive.")
    inputs.add_argument("--directory", type=Path, help="Extracted author archive or directory of bins.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION,
                        help="Bin directory used by the HDAD adapter (default: package vendor directory).")
    parser.add_argument("--dry-run", action="store_true", help="Verify the import without writing files.")
    parser.add_argument("--verify-only", action="store_true", help="Verify bins already in the destination.")
    options = parser.parse_args(args)
    if options.verify_only:
        if options.archive is not None or options.directory is not None or options.dry_run:
            parser.error("--verify-only is used without an input source or --dry-run.")
    elif options.archive is None and options.directory is None:
        parser.error("Supply --archive or --directory, or use --verify-only.")
    try:
        if options.verify_only:
            result = verify_hdad(destination=options.destination)
        else:
            result = install_hdad(archive=options.archive, directory=options.directory,
                                  destination=options.destination, dry_run=options.dry_run)
    except (ThirdPartyError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"HDAD import failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
