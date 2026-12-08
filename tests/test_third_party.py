"""Exercise untrusted-file boundaries of the optional HDAD importer."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import stat
import zipfile

import pytest

from gima3d.third_party import ThirdPartyError, install_hdad, load_provenance, verify_hdad


@pytest.fixture
def hdad_fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    rows = []
    # A small synthetic set of 186 valid bin filenames, independent of the
    # author's contents. The manifest pins the fixture bytes for each test.
    for index, symbols in enumerate(itertools.islice(itertools.product("HCNOF", repeat=4), 186)):
        name = "category-bins-dihed-" + "-".join(symbols)
        data = f"0.000000\n{index + 1}.000000\n".encode()
        (source / name).write_bytes(data)
        rows.append({"name": name, "archive_path": "Supplementary Materials/" + name,
                     "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    manifest = tmp_path / "PROVENANCE.json"
    manifest.write_text(json.dumps({"files": rows}), encoding="utf-8")
    return source, manifest, rows


def _archive(path, source, rows, *, extra=None):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in rows:
            archive.writestr(row["archive_path"], (source / row["name"]).read_bytes())
        if extra:
            for name, value in extra:
                archive.writestr(name, value)
    return path


def test_dry_run_import_verify_and_idempotence(tmp_path, hdad_fixture):
    source, manifest, _ = hdad_fixture
    destination = tmp_path / "destination"
    preview = install_hdad(directory=source, destination=destination, manifest=manifest, dry_run=True)
    assert preview["files_to_install"] == 186
    assert not destination.exists()
    result = install_hdad(directory=source, destination=destination, manifest=manifest)
    assert result["installed_files"] == 186
    assert verify_hdad(destination=destination, manifest=manifest)["verified_files"] == 186
    second = install_hdad(directory=source, destination=destination, manifest=manifest)
    assert second["installed_files"] == 0
    assert second["existing_matching_files"] == 186


def test_archive_only_imports_manifest_bins(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    archive = _archive(tmp_path / "author.zip", source, rows,
                       extra=[("Supplementary Materials/unrelated.txt", b"not imported")])
    destination = tmp_path / "destination"
    install_hdad(archive=archive, destination=destination, manifest=manifest)
    assert {p.name for p in destination.iterdir()} == {row["name"] for row in rows}


@pytest.mark.parametrize("bad_path", ["../escape.txt", "/absolute.txt", "C:/escape.txt",
                                         "dir\\escape.txt", "dir/../escape.txt"])
def test_archive_unsafe_member_rejected_before_writing(tmp_path, hdad_fixture, bad_path):
    source, manifest, rows = hdad_fixture
    archive = _archive(tmp_path / "bad.zip", source, rows, extra=[(bad_path, b"bad")])
    destination = tmp_path / "destination"
    with pytest.raises(ThirdPartyError, match="[Uu]nsafe|[Aa]bsolute"):
        install_hdad(archive=archive, destination=destination, manifest=manifest)
    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_unlisted_bin_rejected(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    archive = _archive(tmp_path / "bad.zip", source, rows,
                       extra=[("Supplementary Materials/category-bins-dist-X-X", b"0\n1\n")])
    with pytest.raises(ThirdPartyError, match="Unlisted"):
        install_hdad(archive=archive, destination=tmp_path / "destination", manifest=manifest)
    assert not (tmp_path / "destination").exists()


def test_bad_hash_rejected_before_writing(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    path = source / rows[-1]["name"]
    path.write_bytes(path.read_bytes().replace(b"0", b"9", 1))
    with pytest.raises(ThirdPartyError, match="SHA256"):
        install_hdad(directory=source, destination=tmp_path / "destination", manifest=manifest)
    assert not (tmp_path / "destination").exists()


def test_existing_conflict_preserved(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    destination = tmp_path / "destination"
    destination.mkdir()
    conflict = destination / rows[-1]["name"]
    conflict.write_bytes(b"existing user file")
    with pytest.raises(ThirdPartyError, match="will not be replaced"):
        install_hdad(directory=source, destination=destination, manifest=manifest)
    assert conflict.read_bytes() == b"existing user file"
    assert list(destination.iterdir()) == [conflict]


def test_archive_link_rejected(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    archive = _archive(tmp_path / "bad.zip", source, rows)
    with zipfile.ZipFile(archive, "a") as handle:
        info = zipfile.ZipInfo("unrelated-link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        handle.writestr(info, "../outside")
    with pytest.raises(ThirdPartyError, match="links or special files"):
        install_hdad(archive=archive, destination=tmp_path / "destination", manifest=manifest)


def test_source_link_and_destination_link_rejected(tmp_path, hdad_fixture):
    source, manifest, rows = hdad_fixture
    source_link = tmp_path / "source_link"
    try:
        source_link.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable in this environment.")
    with pytest.raises(ThirdPartyError, match="Symbolic-link"):
        install_hdad(directory=source_link, destination=tmp_path / "new", manifest=manifest)
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / rows[0]["name"]).symlink_to(source / rows[0]["name"])
    with pytest.raises(ThirdPartyError, match="will not be replaced"):
        install_hdad(directory=source, destination=destination, manifest=manifest)


def test_missing_files_fail_verification(tmp_path, hdad_fixture):
    _, manifest, _ = hdad_fixture
    with pytest.raises(ThirdPartyError, match="missing 186"):
        verify_hdad(destination=tmp_path / "destination", manifest=manifest)


def test_manifest_traversal_rejected(hdad_fixture):
    _, manifest, rows = hdad_fixture
    rows[0]["archive_path"] = "../" + rows[0]["name"]
    manifest.write_text(json.dumps({"files": rows}), encoding="utf-8")
    with pytest.raises(ThirdPartyError, match="Unsafe"):
        load_provenance(manifest)
