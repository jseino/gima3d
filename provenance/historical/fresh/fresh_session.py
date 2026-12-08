"""Bind a new Paper5 run to its own folder and exact science/runner versions."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

RUN_ID = re.compile(r'run_[0-9a-f]{32}')
INPUT_ID = 'a387c7a0f2051496f083'
OUTPUT_NAME = 'TRACE3D_Paper5_Independent_v1'
MARKER = 'fresh_session.json'


def choose_run(requested, current):
    if requested:
        if not RUN_ID.fullmatch(requested):
            raise ValueError('このNotebookで表示された run_ から始まる実行IDを指定してください。')
        return requested, True
    if current:
        if not RUN_ID.fullmatch(current):
            raise ValueError('現在の実行IDを確認できません。')
        return current, False
    return 'run_' + uuid4().hex, False


def paths(root, run_id, runtime, source):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError('実行IDが不正です。')
    root = Path(root).resolve()
    if root.name != OUTPUT_NAME:
        raise ValueError('独立実行専用の保存先を使用してください。')
    output = root / run_id
    job = Path(runtime).resolve() / 'jobs' / run_id
    source = Path(source).resolve()
    for a, b in ((output, source), (job, source), (output, job)):
        if a == b or a in b.parents or b in a.parents:
            raise ValueError('入力・作業領域・結果の保存先が重なっています。')
    return output, job


def session_bytes(run_id, core_hash, runner_hash):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError('実行IDが不正です。')
    record = dict(run_id=run_id, edition='Independent 1.0.0', fixed_input=INPUT_ID,
                  scientific_source_sha256=core_hash, execution_source_sha256=runner_hash)
    return (json.dumps(record, sort_keys=True, indent=2) + '\n').encode()


def open_session(output, job, requested_resume, expected, verifier_factory):
    """Create a unique output, or attach only to an explicitly compatible run."""
    output = Path(output)
    job = Path(job)
    job.mkdir(parents=True, exist_ok=True)
    ticket = job / 'allocated_here.json'
    if not output.is_dir():
        if requested_resume:
            raise FileNotFoundError(f'指定した独立実行のフォルダを確認できません。{output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        # A failed initial remote write may be retried by the kernel that allocated this ID.
        if not ticket.exists():
            with ticket.open('xb') as f:
                f.write(expected)
        output.mkdir()
    marker = output / MARKER
    owned_here = ticket.is_file() and ticket.read_bytes() == expected
    if marker.exists():
        if marker.read_bytes() != expected:
            raise ValueError('この保存先の実行ID・固定入力・同梱コードが一致しません。')
    elif owned_here and not requested_resume:
        tmp = output / ('session-' + uuid4().hex + '.partial')
        with tmp.open('xb') as out:
            out.write(expected)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, marker)
    # On an explicit cold resume the mount may lag. Require proof of the exact
    # existing marker from the storage service, without creating a replacement.
    elif not requested_resume:
        raise ValueError('割当てを確認できない既存フォルダです。')
    bridge = verifier_factory(output)
    try:
        bridge.confirm(marker, hashlib.sha256(expected).hexdigest(), len(expected))
    except BaseException:
        bridge.close()
        raise
    (job / MARKER).write_bytes(expected)
    return bridge


class DiskBridge:
    """Durable local filesystem for Linux Jupyter. No Google authentication or API."""
    def __init__(self, root):
        self.root = Path(root).resolve()

    def close(self):
        pass

    def inventory(self):
        return {p.name: {'size': p.stat().st_size, 'sha256': None}
                for p in self.root.iterdir() if p.is_file()}

    def quota(self, required_bytes=1):
        free = shutil.disk_usage(self.root).free
        if free < required_bytes:
            raise OSError(f'保存先の空き容量が不足しています。残り {free} バイト、必要 {required_bytes} バイト。')
        return {'free_bytes': free}

    def _file(self, name):
        p = self.root / name
        if p.parent.resolve() != self.root or p.is_symlink():
            raise ValueError('独立実行フォルダ内のファイルを指定してください。')
        return p

    def confirm(self, path, sha256, size):
        p = self._file(path)
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError(f'保存ファイルのサイズが一致しません。{p}')
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != sha256:
                raise ValueError(f'保存ファイルのSHA256が一致しません。{p}')

    def fetch(self, name, local_path, sha256, size):
        self.confirm(name, sha256, size)
        shutil.copyfile(self._file(name), local_path)
        return Path(local_path)


class ColabStorage:
    def __init__(self, root):
        import fresh_cloud
        self.api = fresh_cloud
        self.handle = fresh_cloud.start(root)

    def confirm(self, path, sha256, size):
        return self.api.confirm(path, sha256, size)

    def close(self):
        self.handle.close()
