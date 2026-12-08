"""分子ごとの再開可能な保存。永続先はgzip JSON、SQLiteはローカル専用。

同じnamespaceには1プロセスだけが書き込む。旧contextや異なる既存値を
上書きしない。checkpointは検査対象のコード・分子集合・基底等に束縛する。
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3

VERSION = 'TRACE3D_RecordStore_v1'


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf8')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _atomic_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
    temporary.replace(path)


class RecordStore:
    """contextが同じ検証結果だけを再利用する、単一writer向け記録庫。"""

    def __init__(self, persist_dir, scratch_dir, namespace, context: dict,
                 gdb_ids: list, chunk_size=100):
        if not isinstance(namespace, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', namespace):
            raise ValueError('checkpointのnamespaceが不正です。')
        if not isinstance(context, dict):
            raise TypeError('checkpointのcontextはdictで指定してください。')
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or int(chunk_size) < 1:
            raise ValueError('chunk_sizeは正の整数が必要です。')
        self.chunk_size = int(chunk_size)
        self.gdb_ids = list(gdb_ids)
        if not self.gdb_ids or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in self.gdb_ids) or len(set(self.gdb_ids)) != len(self.gdb_ids):
            raise ValueError('gdb_idsには重複のない正整数リストが必要です。')
        self._positions = {gid: i for i, gid in enumerate(self.gdb_ids)}
        self.namespace = namespace
        # JSONで保存可能なcontextの独立コピーを保持し、呼出側の変更を受けない。
        self.context = json.loads(_json_bytes(context))
        self.context_sha256 = _sha(_json_bytes(self.context))
        persist_root = Path(persist_dir).resolve()
        scratch_root = Path(scratch_dir).resolve()
        if scratch_root == persist_root or persist_root in scratch_root.parents:
            raise ValueError('SQLiteのscratch_dirは永続保存先の外に置いてください。')
        if scratch_root == Path('/content/drive') or Path('/content/drive') in scratch_root.parents:
            raise ValueError('SQLiteのscratch_dirにGoogle Driveは指定できません。')
        self.persist_dir = persist_root / namespace
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        identity = {'schema': VERSION, 'namespace': namespace, 'context': self.context,
            'context_sha256': self.context_sha256, 'gdb_ids': self.gdb_ids,
            'chunk_size': self.chunk_size}
        self.identity_sha256 = _sha(_json_bytes(identity))
        manifest = {**identity, 'identity_sha256': self.identity_sha256}
        manifest_path = self.persist_dir / 'manifest.json'
        if manifest_path.exists():
            try:
                observed = json.loads(manifest_path.read_bytes())
            except Exception as exc:
                raise ValueError('checkpointのmanifestを読み取れません。') from exc
            if observed != manifest:
                raise ValueError('checkpointのcontext・分子ID・分割サイズが異なります。別の保存先を使用してください。')
        else:
            if any(self.persist_dir.glob('chunk_*.json.gz')):
                raise ValueError('manifestがないcheckpointを再利用できません。')
            _atomic_bytes(manifest_path, _json_bytes(manifest))
        local_identity = _sha(_json_bytes({'persist_dir': str(self.persist_dir),
            'identity_sha256': self.identity_sha256}))
        self.scratch_dir = scratch_root / ('recordstore_' + local_identity)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.scratch_dir / 'records.sqlite3'
        self._closed = False
        self._writes_since_flush = 0
        self._db = None
        try:
            self._db = sqlite3.connect(self.sqlite_path, timeout=30)
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('PRAGMA synchronous=FULL')
            if self._db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('ローカルSQLiteに破損があります。')
            self._db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            self._db.execute('CREATE TABLE IF NOT EXISTS records (gdb_id INTEGER PRIMARY KEY, position INTEGER UNIQUE NOT NULL, blob BLOB NOT NULL, sha256 TEXT NOT NULL, dirty INTEGER NOT NULL)')
            self._db.execute('CREATE TABLE IF NOT EXISTS chunks (chunk_id INTEGER PRIMARY KEY, file_sha256 TEXT NOT NULL)')
            row = self._db.execute("SELECT value FROM metadata WHERE key='identity_sha256'").fetchone()
            if row is None:
                if self._db.execute('SELECT COUNT(*) FROM records').fetchone()[0]:
                    raise ValueError('識別情報のないローカルcacheは再利用できません。')
                self._db.execute('INSERT INTO metadata VALUES (?,?)', ('identity_sha256', self.identity_sha256))
            elif row[0] != self.identity_sha256:
                raise ValueError('ローカルcacheのcontextが一致しません。')
            self._db.commit()
            # ローカルに「保存済み」と記録したchunkの消失は黙って復旧しない。
            for (chunk_id,) in self._db.execute('SELECT chunk_id FROM chunks'):
                if not self._chunk_path(chunk_id).exists():
                    raise ValueError('保存済みの永続chunkが失われています。')
            # chunkを一つずつ検証・復元し、全cacheをメモリへ載せない。
            for path in sorted(self.persist_dir.glob('chunk_*.json.gz')):
                match = re.fullmatch(r'chunk_(\d{6})\.json\.gz', path.name)
                if match is None:
                    raise ValueError('checkpointのchunk名が不正です。')
                chunk_id = int(match.group(1))
                data = self._read_chunk(path, chunk_id)
                for record in data['records']:
                    self._merge_record(record, dirty=0)
                self._db.execute('INSERT INTO chunks VALUES (?,?) ON CONFLICT(chunk_id) DO UPDATE SET file_sha256=excluded.file_sha256', (chunk_id, _file_sha(path)))
                self._db.commit()
            # 未flushのローカル行も含め、内容のhashと対象IDを行単位で確認する。
            for gid, position, blob, expected in self._db.execute('SELECT gdb_id,position,blob,sha256 FROM records'):
                if gid not in self._positions or self._positions[gid] != position:
                    raise ValueError('ローカルcacheに対象外の分子IDがあります。')
                self._decode(blob, expected)
            # 前回中断後に残った未flush行は、再開時に永続先へ退避する。
            self.flush()
        except Exception:
            if self._db is not None:
                self._db.close()
            self._closed = True
            raise

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError('RecordStoreは既に閉じられています。')

    def _chunk_path(self, chunk_id):
        return self.persist_dir / f'chunk_{int(chunk_id):06d}.json.gz'

    def _chunk_ids(self, chunk_id):
        if isinstance(chunk_id, bool) or not isinstance(chunk_id, int) or not 0 <= chunk_id < (len(self.gdb_ids)+self.chunk_size-1)//self.chunk_size:
            raise ValueError('checkpointのchunk番号が不正です。')
        start = chunk_id * self.chunk_size
        return self.gdb_ids[start:start+self.chunk_size]

    @staticmethod
    def _decode(blob, expected):
        try:
            raw = gzip.decompress(blob)
            if _sha(raw) != expected:
                raise ValueError('checkpoint行のSHA256が一致しません。')
            value = json.loads(raw)
            if not isinstance(value, dict) or _json_bytes(value) != raw:
                raise ValueError('checkpoint行が正規化したdict JSONではありません。')
            return value
        except (OSError, EOFError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError('checkpoint行を復号できません。') from exc

    def _read_chunk(self, path, chunk_id):
        expected_ids = self._chunk_ids(chunk_id)
        try:
            raw = gzip.decompress(Path(path).read_bytes())
            value = json.loads(raw)
        except Exception as exc:
            raise ValueError('永続checkpointのchunkを読み取れません。') from exc
        required = {'schema','namespace','context_sha256','identity_sha256','chunk_id',
            'expected_gdb_ids','gdb_ids','records','payload_sha256'}
        if not isinstance(value, dict) or set(value) != required:
            raise ValueError('永続chunkのschemaが一致しません。')
        payload = {k:v for k,v in value.items() if k != 'payload_sha256'}
        if _sha(_json_bytes(payload)) != value['payload_sha256']:
            raise ValueError('永続chunkのSHA256が一致しません。')
        if (value['schema'] != VERSION or value['namespace'] != self.namespace or
                value['context_sha256'] != self.context_sha256 or value['identity_sha256'] != self.identity_sha256 or
                value['chunk_id'] != chunk_id or value['expected_gdb_ids'] != expected_ids):
            raise ValueError('永続chunkのcontext・分子ID・chunk番号が一致しません。')
        records = value['records']
        if not isinstance(records, list):
            raise ValueError('永続chunkの記録形式が不正です。')
        ids = []
        for record in records:
            if not isinstance(record, dict) or set(record) != {'gdb_id','sha256','payload'}:
                raise ValueError('永続chunkの行schemaが不正です。')
            gid = record['gdb_id']
            if isinstance(gid, bool) or not isinstance(gid, int) or gid not in expected_ids:
                raise ValueError('永続chunkに対象外の分子IDがあります。')
            if not isinstance(record['payload'], dict) or _sha(_json_bytes(record['payload'])) != record['sha256']:
                raise ValueError('永続chunkの行SHA256が一致しません。')
            ids.append(gid)
        if ids != value['gdb_ids'] or len(set(ids)) != len(ids) or ids != [gid for gid in expected_ids if gid in set(ids)]:
            raise ValueError('永続chunkの行順・件数・IDが一致しません。')
        return value

    def _merge_record(self, record, dirty):
        gid = record['gdb_id']
        existing = self._db.execute('SELECT blob,sha256 FROM records WHERE gdb_id=?', (gid,)).fetchone()
        raw = _json_bytes(record['payload'])
        expected = _sha(raw)
        if expected != record['sha256']:
            raise ValueError('記録のSHA256が一致しません。')
        if existing is not None:
            self._decode(existing[0], existing[1])
            if existing[1] != expected:
                raise ValueError(f'GDB{gid}の既存結果を異なる内容で上書きできません。')
            if dirty == 0:
                self._db.execute('UPDATE records SET dirty=0 WHERE gdb_id=?', (gid,))
        else:
            self._db.execute('INSERT INTO records VALUES (?,?,?,?,?)',
                (gid, self._positions[gid], gzip.compress(raw, mtime=0), expected, int(dirty)))

    def get(self, gid):
        self._ensure_open()
        if gid not in self._positions:
            raise KeyError(gid)
        row = self._db.execute('SELECT blob,sha256 FROM records WHERE gdb_id=?', (int(gid),)).fetchone()
        if row is None:
            raise KeyError(gid)
        return self._decode(row[0], row[1])

    def put(self, gid, payload):
        self._ensure_open()
        if isinstance(gid, bool) or not isinstance(gid, int) or gid not in self._positions:
            raise KeyError(gid)
        if not isinstance(payload, dict):
            raise TypeError('checkpointのpayloadはdictが必要です。')
        raw = _json_bytes(payload)
        self._merge_record({'gdb_id': gid, 'sha256': _sha(raw), 'payload': payload}, dirty=1)
        self._db.commit()
        self._writes_since_flush += 1
        if self._writes_since_flush >= self.chunk_size:
            self.flush()

    def __contains__(self, gid):
        self._ensure_open()
        if isinstance(gid, bool) or not isinstance(gid, int) or gid not in self._positions:
            return False
        return self._db.execute('SELECT 1 FROM records WHERE gdb_id=?', (gid,)).fetchone() is not None

    def keys(self):
        self._ensure_open()
        return [row[0] for row in self._db.execute('SELECT gdb_id FROM records ORDER BY position')]

    def flush(self):
        self._ensure_open()
        chunks = [row[0] for row in self._db.execute('SELECT DISTINCT position / ? FROM records WHERE dirty=1 ORDER BY position / ?', (self.chunk_size, self.chunk_size))]
        for chunk_id in chunks:
            chunk_id = int(chunk_id)
            expected_ids = self._chunk_ids(chunk_id)
            path = self._chunk_path(chunk_id)
            if path.exists():
                for record in self._read_chunk(path, chunk_id)['records']:
                    self._merge_record(record, dirty=0)
            start = chunk_id * self.chunk_size
            records = []
            for gid, blob, expected in self._db.execute('SELECT gdb_id,blob,sha256 FROM records WHERE position>=? AND position<? ORDER BY position', (start, start+self.chunk_size)):
                records.append({'gdb_id': gid, 'sha256': expected, 'payload': self._decode(blob, expected)})
            payload = {'schema': VERSION, 'namespace': self.namespace,
                'context_sha256': self.context_sha256, 'identity_sha256': self.identity_sha256,
                'chunk_id': chunk_id, 'expected_gdb_ids': expected_ids,
                'gdb_ids': [r['gdb_id'] for r in records], 'records': records}
            payload['payload_sha256'] = _sha(_json_bytes(payload))
            compressed = gzip.compress(_json_bytes(payload), mtime=0)
            _atomic_bytes(path, compressed)
            self._db.execute('UPDATE records SET dirty=0 WHERE position>=? AND position<?', (start, start+self.chunk_size))
            self._db.execute('INSERT INTO chunks VALUES (?,?) ON CONFLICT(chunk_id) DO UPDATE SET file_sha256=excluded.file_sha256', (chunk_id, _sha(compressed)))
            self._db.commit()
        self._writes_since_flush = 0

    def close(self):
        if self._closed:
            return
        try:
            self.flush()
        finally:
            self._db.close()
            self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False
