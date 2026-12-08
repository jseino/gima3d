"""独立実行で作成した成果物を、保存先で照合した世代別ZIPとして保管する。"""
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import uuid
import zipfile


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def _digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _atomic(path, data):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _relative(name):
    _require(isinstance(name, str) and 0 < len(name) < 1000 and '\\' not in name, '保存対象の名前が不正です。')
    parts = name.split('/')
    _require(all(p not in ('', '.', '..') and not any(ord(c)<32 for c in p) for p in parts),
             '保存対象は配下の相対パスで指定してください。')
    return PurePosixPath(name)


_INDEX = '._paper5_pack_index.json'
_RE = re.compile(r'C~([A-Za-z0-9_-]+)~([0-9]{1,11})~([01])~([a-f0-9]{48})~([a-f0-9]{64})~([1-9][0-9]*)\.json')


def _record(run, key, step, terminal, nonce, sha, size):
    _relative(key)
    _require(type(step) is int and 0 <= step < 10**11 and type(terminal) is bool, '保存番号または完了区分が不正です。')
    tag = base64.urlsafe_b64encode(key.encode()).decode().rstrip('=')
    name = f'C~{tag}~{step}~{int(terminal)}~{nonce}~{sha}~{size}.json'
    _require(len(name) <= 250, '保存キーが長すぎます: '+key)
    return dict(run=run, key=key, step=step, terminal=terminal, nonce=nonce, sha256=sha, size=size,
                blob=f'P~{nonce}~{sha}.zip', receipt=name)


def _decode(run, name):
    match = _RE.fullmatch(name)
    _require(match, '確定記録の名前が不正です: '+name)
    tag, step, end, nonce, sha, size = match.groups()
    key = base64.urlsafe_b64decode(tag + '='*(-len(tag)%4)).decode()
    rec = _record(run, key, int(step), bool(int(end)), nonce, sha, int(size))
    _require(rec['receipt'] == name, '確定記録の表現が一致しません。')
    return rec


def _known_bad(metadata, size, sha):
    return metadata is not None and (
        metadata.get('size') != size or metadata.get('sha256') not in (None, sha))


def _zipinfo(name):
    info=zipfile.ZipInfo(name, date_time=(1980,1,1,0,0,0))
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o600 << 16
    return info


def _pack(path, files):
    _require(files, '空の保存単位です。')
    manifest={}
    with zipfile.ZipFile(path,'w',allowZip64=True) as z:
        for name, source in sorted(files.items()):
            _relative(name)
            _require(name != _INDEX, '予約済みの名前です。')
            source=Path(source)
            _require(source.is_file() and not source.is_symlink(), '保存元の通常ファイルがありません: '+str(source))
            sha=hashlib.sha256()
            with source.open('rb') as inp, z.open(_zipinfo(name),'w',force_zip64=True) as out:
                before=os.fstat(inp.fileno()); size=0
                for chunk in iter(lambda:inp.read(4*1024*1024), b''):
                    sha.update(chunk); out.write(chunk); size+=len(chunk)
                after=os.fstat(inp.fileno())
                _require(size == before.st_size == after.st_size and before.st_mtime_ns==after.st_mtime_ns,
                         '保存中に元ファイルが変わりました: '+str(source))
            manifest[name]={'size':size,'sha256':sha.hexdigest()}
        z.writestr(_zipinfo(_INDEX),_json(manifest))
    with path.open('rb') as f:
        os.fsync(f.fileno())
    return manifest


class FreshStore:
    """cloud_rootは今回のrunの専用フォルダ。local_rootは同じrun専用のローカル管理領域。"""
    def __init__(self, local_root, cloud_root, bridge=None):
        if bridge is None:
            import fresh_cloud as bridge
        self.bridge=bridge
        self.local=Path(local_root).resolve()
        self.cloud=Path(cloud_root).resolve()
        _require(self.local != self.cloud and not self.local.is_relative_to(self.cloud)
                 and not self.cloud.is_relative_to(self.local), '作業領域と結果の保存先が重複しています。')
        _require(self.cloud.is_dir(), '今回の結果の保存先がありません: '+str(self.cloud))
        self.local.mkdir(parents=True,exist_ok=True)
        bind=self.local/'binding.json'
        if bind.exists():
            _require(json.loads(bind.read_bytes())=={'cloud':str(self.cloud)}, 'ローカル領域は別の実行先に属しています。')
        else:
            _atomic(bind, _json({'cloud':str(self.cloud)}))
        self.pending=self.local/'pending'; self.pending.mkdir(exist_ok=True)
        self.cache=self.local/'verified_indexes'; self.cache.mkdir(exist_ok=True)
        self.seen=self.bridge.inventory()
        self.records={}
        self._proofs=set()
        for name in self.seen:
            if name.startswith('C~'):
                rec=_decode(self.cloud.name,name)
                raw=_json(rec)
                if (_known_bad(self.seen[name],len(raw),hashlib.sha256(raw).hexdigest())
                        or rec['blob'] not in self.seen
                        or _known_bad(self.seen.get(rec['blob']),rec['size'],rec['sha256'])):
                    print('未完または不整合の保存物を候補から除外します。',rec['key'],rec['step'],name,flush=True)
                    continue
                self.records.setdefault(rec['key'],{})[name]=rec
        for job in sorted(self.pending.iterdir()):
            entry=job/'publish.json'
            if not entry.is_file():
                # 作成中のローカルZIP。元の計算ファイルはそのまま残す。
                continue
            rec=json.loads(entry.read_bytes())
            _require(_decode(self.cloud.name,rec['receipt'])==rec, 'ローカルの送信待ち記録が不正です。')
            self._finish(job,rec)

    def _proof(self,name,sha,size):
        key=(name,sha,size)
        if key in self._proofs: return
        meta=self.seen.get(name)
        if meta is not None and meta.get('size')==size and meta.get('sha256')==sha:
            self._proofs.add(key)
            return
        self.bridge.confirm(self.cloud/name,sha,size)
        self._proofs.add(key)

    def _check(self,rec):
        body=_json(rec)
        self._proof(rec['receipt'],hashlib.sha256(body).hexdigest(),len(body))
        self._proof(rec['blob'],rec['sha256'],rec['size'])

    def keys(self):
        return sorted(self.records)

    def latest(self,key):
        rs=list(self.records.get(key,{}).values())
        if not rs: return None
        rank=max((r['terminal'],r['step']) for r in rs)
        group=[r for r in rs if (r['terminal'],r['step'])==rank]
        _require(len({(r['size'],r['sha256']) for r in group})==1,'同じ保存番号の内容が複数あります: '+key)
        # 同一ZIPを再送した確定記録が複数なら、Google側の記録が完全なものを優先する。
        def intact(r):
            meta=self.seen.get(r['receipt'],{})
            body=_json(r)
            return meta.get('size')==len(body) and meta.get('sha256')==hashlib.sha256(body).hexdigest()
        chosen=max(group,key=intact)
        self._check(chosen)
        return dict(chosen)

    def _put(self, source, name, sha, size):
        path=self.cloud/name
        if name not in self.seen:
            try:
                f=path.open('xb')
            except FileExistsError:
                pass
            else:
                with f, source.open('rb') as inp:
                    shutil.copyfileobj(inp,f,length=4*1024*1024)
                    f.flush()
                    os.fsync(f.fileno())
        self._proof(name,sha,size)
        self.seen[name]={'size':size,'sha256':sha}

    def _forget(self,rec):
        for name in (rec['receipt'],rec['blob']):
            (self.cloud/name).unlink(missing_ok=True)
            self.seen.pop(name,None)
        self.records[rec['key']].pop(rec['receipt'],None)

    def _prune(self, rec):
        rows=list(self.records[rec['key']].values())
        ranks=sorted({(r['terminal'],r['step']) for r in rows},reverse=True)
        keep=ranks[:1 if rec['terminal'] else 2]
        for other in rows:
            if (other['terminal'],other['step']) not in keep:
                try: self._forget(other)
                except OSError as exc:
                    print('前の世代の整理を保留しました。新しい世代は保存先で確認済みです。',exc,flush=True)

    def _finish(self,job,rec):
        # 前回の書込みが確定記録の途中で中断した場合、同じローカルZIPから再送する。
        named=self.seen.get(rec['receipt'])
        raw=_json(rec)
        if (_known_bad(named,len(raw),hashlib.sha256(raw).hexdigest())
                or _known_bad(self.seen.get(rec['blob']),rec['size'],rec['sha256'])):
            self.records.get(rec['key'],{}).pop(rec['receipt'],None)
        current=self.latest(rec['key'])
        rank=lambda r:(r['terminal'],r['step'])
        if current and rank(current)>=rank(rec):
            if rank(current)==rank(rec):
                _require(current['sha256']==rec['sha256'], '同じ保存番号の結果が既存記録と異なります: '+rec['key'])
            self._prune(current)
            shutil.rmtree(job)
            return current
        pack=job/'payload.zip'
        _require(pack.is_file() and pack.stat().st_size==rec['size'] and _digest(pack)==rec['sha256'],
                 '送信待ちのローカルZIPを照合できません: '+str(job))
        try:
            # 中断で部分ファイルが残った場合は、旧名を上書きせず新しい名前で送信する。
            for name,sha,size in ((rec['blob'],rec['sha256'],rec['size']),
                                 (rec['receipt'],hashlib.sha256(_json(rec)).hexdigest(),len(_json(rec)))):
                path=self.cloud/name
                known=self.seen.get(name)
                if _known_bad(known,size,sha) or (known is None and path.exists()
                        and (path.stat().st_size!=size or _digest(path)!=sha)):
                    rec=_record(self.cloud.name,rec['key'],rec['step'],rec['terminal'],rec['nonce'][:32]+uuid.uuid4().hex[:16],rec['sha256'],rec['size'])
                    _atomic(job/'publish.json',_json(rec))
                    break
            body=_json(rec); note=job/'receipt.json'; _atomic(note,body)
            self.bridge.quota(required_bytes=(0 if rec['blob'] in self.seen else rec['size'])+len(body))
            self._put(pack,rec['blob'],rec['sha256'],rec['size'])
            self._put(note,rec['receipt'],hashlib.sha256(body).hexdigest(),len(body))
            self.records.setdefault(rec['key'],{})[rec['receipt']]=rec
            self._prune(rec)
            shutil.rmtree(job)
            return rec
        except Exception:
            print('保存先でファイルを確認できませんでした。元の学習出力と送信待ちZIPを保持しました。',job,flush=True)
            raise

    def publish(self,key,step,files,*,terminal=False):
        # 全バイトをローカルで完成させてから送信し、失敗時は同じランタイムで送信だけを再開できる。
        job=Path(tempfile.mkdtemp(prefix='out_',dir=self.pending))
        try:
            pack=job/'payload.zip'
            manifest=_pack(pack,files)
            rec=_record(self.cloud.name,key,step,terminal,hashlib.sha256(_json(manifest)).hexdigest()[:32]+uuid.uuid4().hex[:16],_digest(pack),pack.stat().st_size)
            _atomic(self.cache/(rec['sha256']+'.json'),_json(manifest))
            _atomic(job/'publish.json',_json(rec))
        except BaseException:
            shutil.rmtree(job)
            raise
        return self._finish(job,rec)

    def restore(self,key,dest):
        rec=self.latest(key)
        if rec is None: return None
        dest=Path(dest).resolve()
        _require(not dest.is_relative_to(self.cloud), '学習用のローカル出力先を指定してください。')
        dest.mkdir(parents=True,exist_ok=True)
        cache=self.cache/(rec['sha256']+'.json')
        def target(name):
            rel=_relative(name)
            out=dest.joinpath(*rel.parts)
            _require(out.resolve()==out and not out.is_symlink(), '再開先にシンボリックリンクがあります: '+str(out))
            return out
        if cache.is_file():
            cached=cache.read_bytes()
            if hashlib.sha256(cached).hexdigest()[:32]==rec['nonce'][:32]:
                index=json.loads(cached)
                if index and all(target(n).is_file() and target(n).stat().st_size==entry['size']
                                 and _digest(target(n))==entry['sha256'] for n,entry in index.items()):
                    return rec
        with tempfile.TemporaryDirectory(prefix='restore_',dir=self.local) as tmp:
            tmp=Path(tmp)
            # ローカルに残る正確なZIPがない場合は、確認済みのDrive側から読む。
            pack=self.cloud/rec['blob']
            if not pack.is_file() or pack.stat().st_size!=rec['size'] or _digest(pack)!=rec['sha256']:
                pack=tmp/'input.zip'
                self.bridge.fetch(rec['blob'],pack,rec['sha256'],rec['size'])
                _require(pack.stat().st_size==rec['size'] and _digest(pack)==rec['sha256'],'回収したZIPが一致しません。')
            with zipfile.ZipFile(pack) as z:
                index_bytes=z.read(_INDEX)
                _require(hashlib.sha256(index_bytes).hexdigest()[:32]==rec['nonce'][:32],
                         'ZIP内の目録が確定記録と一致しません。')
                manifest=json.loads(index_bytes)
                _require(isinstance(manifest,dict) and manifest and len(z.namelist())==len(manifest)+1 and
                         set(z.namelist())==set(manifest)|{_INDEX},'ZIP内の保存項目が一致しません。')
                replacements=[]
                for name,spec in manifest.items():
                    out=target(name)
                    if out.is_file() and out.stat().st_size==spec['size'] and _digest(out)==spec['sha256']:
                        continue
                    stage=tmp/'tree'/name
                    stage.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as inp, stage.open('xb') as f:
                        shutil.copyfileobj(inp,f,length=4*1024*1024)
                    _require(stage.stat().st_size==spec['size'] and _digest(stage)==spec['sha256'],
                             '再開ファイルのサイズまたはSHA256が一致しません: '+name)
                    replacements.append((stage,out))
                # 完了記録は対応するモデルと予測の配置後に復元する。
                for stage,out in sorted(replacements,key=lambda pair:pair[1].name=='completed.json'):
                    out.parent.mkdir(parents=True,exist_ok=True)
                    os.replace(stage,out)
                _atomic(cache,_json(manifest))
        return rec

    def publish_return(self,local_zip):
        path=Path(local_zip)
        sha=_digest(path); size=path.stat().st_size
        name=f'TRACE3D_Paper5_Return_{sha}.zip'
        out=self.cloud/name
        if out.exists() and (out.stat().st_size!=size or _digest(out)!=sha):
            name=f'TRACE3D_Paper5_Return_{sha}_{uuid.uuid4().hex[:12]}.zip'
        self.bridge.quota(required_bytes=0 if name in self.seen else size)
        self._put(path,name,sha,size)
        return self.cloud/name
