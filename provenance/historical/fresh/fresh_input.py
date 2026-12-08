"""Stage only the frozen Paper5 inputs on a local filesystem before training."""
import ast
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

# File bytes from the 10,000-molecule validation return and its matrix receipt.
MATRIX = 'features_raw_float64.npy'
INPUTS = Path('checkpoints/inputs')
MANIFEST = str(INPUTS / 'manifest.json')
HASHES = {
    'validation_summary.json': 'cab19c8e79ad8bf98b33ea3c95cb896c66bcaf15b4013c8a3f4763577eb94335',
    'protocol.json': 'cf5e008221d51e3a6472a4b29b591430ea13d53ed36d6fd185451ec4890975ce',
    'dataset.json': '10329c2ad7bb18679cdb5af410b0b16088daf9c214536f7aed8bdbb56e7117b8',
    'descriptor_schema.json': '8f2ac80f4c4c7dd42a35965a95c46abd1693caf2221a3a2e7a183cf77e0d6b43',
    'basis.json': 'c101c2a86cb88f488d2d88b8ca52a23dd93bca50610c536cf4636530171e47b9',
    'targets.json': 'f439f6f9d2afdd6fa76100c942bddd5cbe4189eeebbcdfded010a8ad913eea92',
    'input_summary.json': '6f9f9405598d50e941c2790175fc9b5ec88db0f05b51881402674a3c5aff7e53',
    MATRIX: 'c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d',
    # Canonical RecordStore manifest reconstructed from the pinned dataset and protocol.
    MANIFEST: '1774a591e4be76a9ad71741ab55b91bc923efd41cd0cddcf28d22233b541eb2f',
}
SHAPE = (10000, 2756)
# digest([[gdb_id, input_hash], ...]) from the 10,000 per-molecule validation records.
MOLECULES_SHA = '0734c9f861f92cef9db229a730c878fabd28c279c7fd5222f3b42f7e53ce30d0'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _verify_file(path, expected):
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    if value != expected:
        raise ValueError(f'{path.name} のSHA256が確定版と一致しません。')


def _verify_matrix(path):
    with path.open('rb') as stream:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError('特徴行列のNPY形式が不正です。')
        version = stream.read(2)
        if version not in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
            raise ValueError('特徴行列のNPY版を読み取れません。')
        size = int.from_bytes(stream.read(2 if version[0] == 1 else 4), 'little')
        if not 1 <= size <= 65536:
            raise ValueError('特徴行列のNPYヘッダ長が不正です。')
        meta = ast.literal_eval(stream.read(size).decode('ascii').strip())
        if (meta['shape'] != SHAPE or meta['descr'] != '<f8'
                or path.stat().st_size != stream.tell() + SHAPE[0] * SHAPE[1] * 8):
            raise ValueError('特徴行列の行数・列数・型・長さが確定版と一致しません。')


def _manifest(root):
    manifest = json.loads((root / MANIFEST).read_bytes())
    ids = json.loads((root / 'dataset.json').read_bytes())['execution_gdb_ids']
    if manifest['gdb_ids'] != ids or manifest['context']['execution_ids'] != ids:
        raise ValueError('入力チャンクの分子順が確定版と一致しません。')
    return manifest


def _chunks(manifest):
    ids = manifest['gdb_ids']
    size = manifest['chunk_size']
    for index, start in enumerate(range(0, len(ids), size)):
        yield index, INPUTS / f'chunk_{index:06d}.json.gz', ids[start:start + size]


def _verify_chunk(path, index, ids, manifest):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        value = json.load(source)
    fields = {'schema', 'namespace', 'context_sha256', 'identity_sha256', 'chunk_id',
              'expected_gdb_ids', 'gdb_ids', 'records', 'payload_sha256'}
    if set(value) != fields or not isinstance(value['records'], list):
        raise ValueError(f'{path.name} のファイル形式が確定版と一致しません。')
    payload_sha = value.pop('payload_sha256')
    if (_digest(value) != payload_sha or value['chunk_id'] != index
            or value['expected_gdb_ids'] != ids or value['gdb_ids'] != ids
            or [r['gdb_id'] for r in value['records']] != ids
            or any(value[k] != manifest[k] for k in ('schema', 'namespace', 'identity_sha256', 'context_sha256'))):
        raise ValueError(f'{path.name} の対象・順序・SHA256が一致しません。')
    hashes = []
    for row in value['records']:
        gid, payload = row['gdb_id'], row['payload']
        if set(row) != {'gdb_id', 'sha256', 'payload'} or _digest(payload) != row['sha256']:
            raise ValueError(f'分子 {gid} の入力記録SHA256が一致しません。')
        mol = payload['molecule']
        if mol['gdb_id'] != gid or mol['serialization_sha256'] != _digest({
                k: v for k, v in mol.items() if k != 'serialization_sha256'}):
            raise ValueError(f'分子 {gid} の保存内容SHA256が一致しません。')
        member_ids = []
        for member in mol['members']:
            labels = member['labels']
            ident = _digest({'gdb_id': gid, 'graph': labels, 'coordinates': mol['xyz'],
                             'version': 'trace_common_structure_frozen_v1_20261116'})
            if (ident != member['input_hash'] or _digest(labels) != member['graph_hash']
                    or labels['elements'] != mol['elements']):
                raise ValueError(f'分子 {gid} の座標・元素・結合の識別情報が一致しません。')
            member_ids.append(ident)
        ident = _digest({'version': mol['version'], 'weight_rule': mol['weight_rule'],
                         'member_input_hashes': sorted(member_ids)})
        if not member_ids or len(member_ids) != mol['n_assignments'] or ident != mol['input_hash']:
            raise ValueError(f'分子 {gid} の対応候補の識別情報が一致しません。')
        hashes.append([gid, ident])
    return hashes


def _stage(root, source=None):
    def copy(relative):
        if source is not None:
            src = source / relative
            if not src.is_file():
                raise FileNotFoundError(f'前段の確定入力が不足しています。必要なファイル: {src}')
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / relative)

    for name, expected in HASHES.items():
        copy(name)
        if name == MANIFEST:
            # The upstream run archived its identity, independent of JSON indentation.
            if _digest(json.loads((root / name).read_bytes())) != expected:
                raise ValueError('入力チャンクのmanifest識別情報が確定版と一致しません。')
        else:
            _verify_file(root / name, expected)
    _verify_matrix(root / MATRIX)
    manifest = _manifest(root)
    hashes = []
    for index, name, ids in _chunks(manifest):
        copy(name)
        hashes.extend(_verify_chunk(root / name, index, ids, manifest))
    if len(hashes) != SHAPE[0] or _digest(hashes) != MOLECULES_SHA:
        raise ValueError('全分子の入力ハッシュと順序が合格済み検証記録と一致しません。')


def snapshot(source, destination):
    """Return a complete verified local input path. The source is read-only."""
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('前段の入力とローカルの保存先には、独立したフォルダを指定してください。')
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / ('.' + destination.name + '.snapshot.lock')
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            _stage(destination)
        else:
            with tempfile.TemporaryDirectory(prefix='.paper5-input-', dir=destination.parent) as tmp:
                root = Path(tmp) / 'input'
                _stage(root, source)
                os.rename(root, destination)
    print(f'入力照合完了　{SHAPE[0]:,}分子 × {SHAPE[1]:,}列　{destination}', flush=True)
    return destination
