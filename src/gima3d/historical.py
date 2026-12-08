"""過去の計算記録を原文で検査し、現行データと区別して扱う。

過去のPythonソースは出典確認・当時の再集計だけに用いる。現行の
記述子計算と学習はGIMAの名前空間を使用する。
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

SOURCE_ARCHIVE_SHA256 = "e455a7709ffac23f3459c37dc978f3bff27ef603be9b4c02a8960e6a72270f05"
VALIDATOR_SHA256 = "e72541afdebbcfcfc8d70f2387f4da9158b8455ef644c186ab3b62f39756a450"


def _root(repository_root=None):
    from .resources import repository_root as resolve
    return Path(resolve(repository_root)).resolve()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _archive(repository_root=None):
    path = _root(repository_root) / "provenance/historical/source_rc1.zip"
    if _sha(path) != SOURCE_ARCHIVE_SHA256:
        raise ValueError("保存した過去のソースarchiveのSHA256が一致しません。")
    return path


@contextmanager
def historical_source_directory(repository_root=None):
    """照合済み過去ソースを一時展開し、srcの絶対パスを返す。"""
    with tempfile.TemporaryDirectory(prefix="gima3d_historical_") as directory:
        destination = Path(directory)
        with zipfile.ZipFile(_archive(repository_root)) as archive:
            for member in archive.infolist():
                relative = PurePosixPath(member.filename)
                if relative.is_absolute() or ".." in relative.parts or "\\" in member.filename:
                    raise ValueError("過去archiveに不正なパスがあります。")
                mode = (member.external_attr >> 16) & 0o170000
                if mode not in (0, 0o100000, 0o040000):
                    raise ValueError("過去archiveに通常ファイル以外が含まれます。")
                if member.is_dir():
                    continue
                output = destination.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(member))
        source = destination / "src"
        if not source.is_dir():
            raise ValueError("過去archiveのsrcディレクトリがありません。")
        yield source


def load_historical_validator(repository_root=None):
    path = _root(repository_root) / "provenance/historical/fresh/fresh_input.py"
    if _sha(path) != VALIDATOR_SHA256:
        raise ValueError("過去の入力照合プログラムのSHA256が一致しません。")
    spec = importlib.util.spec_from_file_location("_gima3d_historical_input_validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identity_versions(repository_root=None):
    """旧形式の識別文字列を、保存ソースのASTから実行せずに読み取る。"""
    root = _root(repository_root)
    protocol = json.loads((root / "provenance/historical/frozen/protocol.json").read_bytes())
    values = {}
    with zipfile.ZipFile(_archive(root)) as archive:
        for filename in ("common_input.py", "molecule.py", "descriptor.py"):
            candidates = [name for name in archive.namelist() if name.endswith("/" + filename)]
            if len(candidates) != 1:
                raise ValueError("過去ソースを一意に決定できません: " + filename)
            data = archive.read(candidates[0])
            if hashlib.sha256(data).hexdigest() != protocol["sources"][filename]:
                raise ValueError("過去ソースのprotocol照合に失敗しました: " + filename)
            found = {}
            for node in ast.parse(data).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ("VERSION", "SERIALIZATION_SCHEMA", "WEIGHT_RULE"):
                            found[target.id] = node.value.value
            if not isinstance(found.get("VERSION"), str):
                raise ValueError("過去ソースの版を取得できません: " + filename)
            values[filename.removesuffix(".py")] = found
    return values


def historical_molecule_identity(molecule_payload, versions):
    """同じラベル・座標を過去の識別規則へ投影する。payloadは変更しない。"""
    member_ids = [_digest({"gdb_id": molecule_payload["gdb_id"], "graph": row["labels"],
                           "coordinates": molecule_payload["xyz"],
                           "version": versions["common_input"]["VERSION"]})
                  for row in molecule_payload["members"]]
    return _digest({"version": versions["molecule"]["VERSION"],
                    "weight_rule": molecule_payload["weight_rule"],
                    "member_input_hashes": sorted(member_ids)})


def migrate_descriptor_schema(schema, repository_root=None):
    """過去schemaの完全性を確認し、版名と識別値だけを現行形式へ移す。"""
    from gima3d_fixed.descriptor import FrozenDescriptor, VERSION
    current = deepcopy(schema)
    old_hash = current.pop("schema_hash", None)
    if old_hash != _digest(current):
        raise ValueError("移行元schemaのSHA256が一致しません。")
    old_version = identity_versions(repository_root)["descriptor"]["VERSION"]
    if current.get("policy", {}).get("version") != old_version:
        raise ValueError("移行対象の過去schema形式が異なります。")
    current["policy"]["version"] = VERSION
    current["schema_hash"] = _digest(current)
    FrozenDescriptor.from_dict(current)
    return current


def verify_historical_input(input_dir, repository_root=None):
    """過去の固定109ファイルを原版照合器で読み取り専用検査する。"""
    root = Path(input_dir).expanduser().resolve()
    validator = load_historical_validator(repository_root)
    validator._stage(root)
    manifest = json.loads((root / validator.MANIFEST).read_bytes())
    names = list(validator.HASHES) + [str(name) for _, name, _ in validator._chunks(manifest)]
    return {"status": "verified", "input_dir": str(root), "n_files": len(names),
            "matrix_shape": list(validator.SHAPE), "matrix_sha256": validator.HASHES[validator.MATRIX],
            "ordered_molecule_identity_sha256": validator.MOLECULES_SHA,
            "files_sha256": {name: _sha(root / name) for name in names},
            "scope": "過去の固定入力の検査。現在のGIMA形式への移行や新しい幾何検証ではありません。",
            "historical_only": True}


def export_historical_input(input_dir, output, repository_root=None):
    """確認済みの過去入力を新しいZIPへ保存し、原文を保持する。"""
    root, output = [Path(p).expanduser().resolve() for p in (input_dir, output)]
    if output == root or root in output.parents:
        raise ValueError("過去入力と書き出し先は独立した場所を指定してください。")
    if output.exists():
        raise FileExistsError("既存の書き出し先を上書きしません: " + str(output))
    report = verify_historical_input(root, repository_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".gima3d_history_", suffix=".zip", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in report["files_sha256"]:
                archive.write(root / name, name)
            archive.writestr("HISTORICAL_INPUT_MANIFEST.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        with zipfile.ZipFile(temporary) as archive:
            for name, expected in report["files_sha256"].items():
                with archive.open(name) as stream:
                    h = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(block)
                    if h.hexdigest() != expected:
                        raise ValueError("書き出し中に過去入力が変化しました: " + name)
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"status": "exported", "output": str(output), "zip_sha256": _sha(output),
            "size_bytes": output.stat().st_size, "n_input_files": report["n_files"],
            "historical_only": True}
