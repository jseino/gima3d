"""独立実行専用。Colab親の認証で、一つのDriveフォルダ内の確定ファイルだけを読み取る。"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import threading
import time
from urllib.parse import quote


SOCKET_ENV = 'FRESH_PAPER5_CLOUD_SOCKET'
API = 'https://www.googleapis.com/drive/v3/'
FOLDER = 'application/vnd.google-apps.folder'
MAX_SECONDS = 240
DOWNLOAD_SECONDS = 600
MAX_REQUEST = 8192
MAX_REPLY = 8 * 1024 * 1024
HASH = re.compile(r'[0-9a-f]{64}')
SAFE_ID = re.compile(r'[A-Za-z0-9_-]+')


class CloudError(RuntimeError):
    pass


class Retryable(CloudError):
    def __init__(self, message, after=0):
        super().__init__(message)
        self.after = after


def require(check, message):
    if not check:
        raise CloudError(message)


def leaf(name):
    require(isinstance(name, str) and 0 < len(name) <= 255 and name not in ('.', '..')
            and '/' not in name and '\\' not in name and all(ord(c) >= 32 for c in name),
            '保存先には独立実行フォルダ直下のファイル名を指定してください。')
    return name


def validate(sha256, size):
    require(isinstance(sha256, str) and HASH.fullmatch(sha256)
            and type(size) is int and size >= 0, '期待するファイルのSHA256またはサイズが不正です。')


def quoted(text):
    return "'" + text.replace('\\', '\\\\').replace("'", "\\'") + "'"


def transport_errors():
    import requests
    classes = (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
               requests.exceptions.ChunkedEncodingError, TimeoutError, ConnectionResetError)
    try:
        from google.auth.exceptions import TransportError
        return classes + (TransportError,)
    except ImportError:
        return classes


class Remote:
    def __init__(self, session, output_dir, my_drive, *, duration=MAX_SECONDS, pause=time.sleep):
        self.session = session
        self.output = Path(output_dir).resolve(strict=True)
        self.base = Path(my_drive).resolve(strict=True)
        require(self.output != self.base and self.output.is_relative_to(self.base),
                '新規実行の保存先はマイドライブの専用フォルダ内に設定してください。')
        self.folder_id = None
        self.duration = duration
        self.pause = pause
        self.transport = transport_errors()

    def retry(self, action, operation, *, duration=None):
        # API問合せだけでなく、ダウンロード途中のReadTimeout、切断も同じ期限内で再試行する。
        deadline = time.monotonic() + (self.duration if duration is None else duration)
        for attempt in range(1, 13):
            try:
                return operation(deadline)
            except (Retryable, *self.transport) as exc:
                reason = f'{type(exc).__name__}: {exc}'
                delay = max(min(2 ** (attempt - 1), 20), getattr(exc, 'after', 0))
                remaining = deadline - time.monotonic()
                if attempt >= 12 or remaining <= delay:
                    raise CloudError(f'{action}を確定できません（{attempt}回の試行）。{reason}') from exc
                print(f'Drive {action}を再試行します（{attempt}回目、{delay:g}秒待機）。{reason}', flush=True)
                self.pause(delay)

    def get(self, resource, params, deadline, *, stream=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Retryable('照合期限に達しました。')
        response = self.session.get(API + resource, params=params, stream=stream,
                                    timeout=(min(12, remaining), min(45, remaining)))
        code = response.status_code
        if 200 <= code <= 299:
            return response
        try:
            try:
                reasons = {r.get('reason') for r in response.json().get('error', {}).get('errors', [])}
            except (TypeError, ValueError, AttributeError):
                reasons = set()
            if (reasons & {'storageQuotaExceeded','dailyLimitExceeded','insufficientFilePermissions'}):
                raise CloudError(f'Driveの容量・利用枠または権限を確認してください（HTTP {code}、{reasons}）。')
            if code in (404,408,429,500,502,503,504) or reasons & {'rateLimitExceeded','userRateLimitExceeded','backendError'}:
                retry_after = str(response.headers.get('Retry-After', ''))
                raise Retryable(f'HTTP {code} {sorted(str(r) for r in reasons)}',
                                int(retry_after) if retry_after.isdecimal() else 0)
            raise CloudError(f'Driveへのアクセスを確認してください（HTTP {code}、{reasons}）。')
        finally:
            response.close()

    def pages(self, parent, name, deadline):
        query = f'{quoted(parent)} in parents and trashed = false'
        if name is not None:
            query += ' and name = '+quoted(name)
        params = {'q':query, 'spaces':'drive', 'corpora':'user', 'pageSize':1000,
                  'fields':'nextPageToken,incompleteSearch,files(id,name,parents,mimeType,size,version,sha256Checksum)'}
        tokens = set()
        while True:
            with self.get('files', params, deadline) as r:
                data = r.json()
            if data.get('incompleteSearch'):
                raise Retryable('Google側が検索未完了と応答しました。')
            rows = data.get('files')
            require(isinstance(rows,list),'Driveがファイル一覧を返しませんでした。')
            for row in rows:
                require(isinstance(row,dict) and isinstance(row.get('id'),str) and SAFE_ID.fullmatch(row['id'])
                        and isinstance(row.get('name'),str) and isinstance(row.get('mimeType'),str),
                        'Driveのファイル情報が不正です。')
                if parent != 'root':
                    require(row.get('parents') == [parent], '照合中にDriveの保存先フォルダが変わりました。')
                yield row
            token = data.get('nextPageToken')
            if not token:
                return
            require(isinstance(token,str) and token not in tokens, 'Driveの一覧を最後まで照合できません。')
            tokens.add(token)
            params['pageToken'] = token

    def one(self, parent, name, deadline):
        rows = list(self.pages(parent, leaf(name), deadline))
        if not rows:
            raise Retryable(f'Google側に {name} がまだ反映されていません。')
        require(len(rows)==1 and rows[0]['name']==name, '同名ファイルが重複しています: '+name)
        return rows[0]

    def resolve_folder(self, deadline):
        if self.folder_id is None:
            parent = 'root'
            for part in self.output.relative_to(self.base).parts:
                row = self.one(parent, part, deadline)
                require(row['mimeType']==FOLDER, '保存先がDriveフォルダではありません。')
                parent = row['id']
            self.folder_id = parent
        return self.folder_id

    def quota(self, required=1):
        require(type(required) is int and required >= 0,'空き容量の確認値が不正です。')
        def check(deadline):
            with self.get('about',{'fields':'storageQuota(limit,usage)'},deadline) as r:
                data = r.json().get('storageQuota',{})
            require(str(data.get('usage','')).isdigit(),'Google側の容量を読めません。')
            if 'limit' in data:
                require(str(data['limit']).isdigit(),'Google側の上限値を読めません。')
            left = int(data['limit'])-int(data['usage']) if 'limit' in data else None
            require(left is None or left >= required, f'Google Driveの空き容量が不足しています。残り {left} バイト、必要 {required} バイト。')
            return {'free_bytes':left}
        return self.retry('容量確認', check)

    def inventory(self):
        def check(deadline):
            result={}
            for row in self.pages(self.resolve_folder(deadline), None, deadline):
                if row['mimeType'].startswith('application/vnd.google-apps.'):
                    continue
                name=leaf(row['name'])
                require(name not in result,'同名ファイルがDriveにあります: '+name)
                require(str(row.get('size','')).isdigit(),'Google側でサイズを確認できません: '+name)
                sha=row.get('sha256Checksum')
                require(sha is None or (isinstance(sha,str) and HASH.fullmatch(sha)),'Google側のSHA256が不正です。')
                result[name]={'id':row['id'],'size':int(row['size']),'sha256':sha}
            return result
        return self.retry('独立実行フォルダの一覧確認',check)

    def verify(self, name, sha256, size, destination=None):
        validate(sha256,size)
        name=leaf(name)
        def check(deadline):
            row=self.one(self.resolve_folder(deadline),name,deadline)
            require(not row['mimeType'].startswith('application/vnd.google-apps.'),'確認対象は通常ファイルに限ります。')
            if str(row.get('size')) != str(size):
                raise Retryable('ファイルサイズの反映を待っています: '+name)
            observed=row.get('sha256Checksum')
            require(observed is None or (isinstance(observed, str) and HASH.fullmatch(observed)),
                    'Google側が有効なSHA256を返しませんでした。')
            if observed is not None and observed != sha256:
                raise Retryable('完全一致するファイル内容の反映を待っています: '+name)
            if destination is not None or observed is None:
                from contextlib import nullcontext
                digest=hashlib.sha256()
                total=0
                with (destination.open('wb') if destination is not None else nullcontext()) as output:
                    with self.get('files/'+quote(row['id'],safe=''),{'alt':'media'},deadline,stream=True) as resp:
                        for chunk in resp.iter_content(chunk_size=2**20):
                            if time.monotonic() > deadline:
                                raise Retryable('ダウンロードの期限に達しました。')
                            total+=len(chunk)
                            require(total <= size,'Driveから取得したデータが期待サイズを超えました。')
                            digest.update(chunk)
                            if output is not None:
                                output.write(chunk)
                if total!=size or digest.hexdigest()!=sha256:
                    raise Retryable('取得したデータのサイズ・SHA256が一致しません。')
            return {'id':row['id'],'name':name,'size':size,'sha256':sha256}
        return self.retry('保存内容の確認',check,duration=DOWNLOAD_SECONDS if destination is not None else None)


def _jsonline(value):
    return (json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n').encode()


def _send(path, payload):
    tmp=path.with_suffix(path.suffix+'.writing')
    with tmp.open('xb') as stream:
        stream.write(payload)
    os.replace(tmp,path)


def _read(path,limit):
    with path.open('rb') as f:
        data=f.read(limit+1)
    require(0<len(data)<=limit and data.endswith(b'\n'),'照合要求または応答の記録が不正です。')
    return json.loads(data)


class Bridge:
    def __init__(self, remote):
        self.remote=remote
        self.temp=tempfile.TemporaryDirectory(prefix='paper5-new-',dir='/tmp')
        self.folder=Path(self.temp.name)
        self.socket_path=str(self.folder)
        self.stop_event=threading.Event()
        self.online=self.folder/'online'
        self.online.write_text(str(os.getpid()))
        self.thread=threading.Thread(target=self.serve,daemon=True)
        self.thread.start()
        os.environ[SOCKET_ENV]=self.socket_path

    def serve(self):
        try:
            while not self.stop_event.is_set():
                for request in sorted(self.folder.glob('*.request')):
                    if not re.fullmatch('[0-9a-f]{32}',request.stem):
                        continue
                    try:
                        result=self.handle(_read(request,MAX_REQUEST))
                        reply=_jsonline({'result':result})
                        require(len(reply)<=MAX_REPLY,'Driveフォルダ内のファイル数が多すぎます。')
                    except Exception as exc:
                        reply=_jsonline({'error':f'{type(exc).__name__}: {exc}'})
                    _send(request.with_suffix('.reply'),reply)
                    request.unlink(missing_ok=True)
                self.stop_event.wait(0.08)
        finally:
            self.online.unlink(missing_ok=True)

    def handle(self,data):
        op=data.get('op')
        if op=='quota':
            return self.remote.quota(data['bytes'])
        if op=='inventory':
            return self.remote.inventory()
        require(op in ('confirm','fetch'),'未対応のDrive照合要求です。')
        path=Path(data['name'])
        if path.is_absolute():
            require(path.parent==self.remote.output,'独立実行のフォルダ外からの照合要求です。')
        else:
            leaf(str(path))
        payload=self.folder/(secrets.token_hex(16)+'.payload') if op=='fetch' else None
        try:
            result=self.remote.verify(path.name,data['sha256'],data['size'],payload)
        except BaseException:
            if payload is not None: payload.unlink(missing_ok=True)
            raise
        if payload is not None:
            result['payload']=payload.name
        return result

    def close(self):
        self.stop_event.set()
        self.thread.join()
        self.remote.session.close()
        self.temp.cleanup()
        if os.environ.get(SOCKET_ENV)==self.socket_path:
            os.environ.pop(SOCKET_ENV,None)


def start(output_dir, *, my_drive='/content/drive/MyDrive'):
    """Colabが接続中のフォルダに確認ファイルを作り、Google側でその内容を検査する。"""
    from google.colab import auth
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    base=Path(my_drive)
    require(os.path.ismount(base.parent),'先にGoogle Drive接続セルを実行してください。')
    destination=Path(output_dir).resolve(strict=True)
    auth.authenticate_user()
    cred,_=google.auth.default(scopes=['https://www.googleapis.com/auth/drive.readonly'])
    session=AuthorizedSession(cred)
    remote=Remote(session,destination,base)
    try:
        status=remote.quota()
        nonce=secrets.token_bytes(64)
        path=destination/('probe-'+secrets.token_hex(12)+'.check')
        with path.open('xb') as out:
            out.write(nonce)
            out.flush()
            os.fsync(out.fileno())
        remote.verify(path.name,hashlib.sha256(nonce).hexdigest(),len(nonce))
        path.unlink(missing_ok=True)
        handle=Bridge(remote)
    except BaseException:
        session.close()
        raise
    print('独立実行フォルダとGoogle側の書込みを確認しました。空き容量（バイト）',status['free_bytes'],flush=True)
    return handle


def _rpc(op, **fields):
    address=os.environ.get(SOCKET_ENV)
    require(bool(address),'独立実行のDrive照合を開始してください。')
    folder=Path(address)
    require((folder/'online').is_file(),'独立実行の照合サービスが起動していません。')
    req=folder/(secrets.token_hex(16)+'.request')
    reply=req.with_suffix('.reply')
    request=_jsonline(dict(op=op,**fields))
    require(len(request)<=MAX_REQUEST,'Drive照合の要求が長すぎます。')
    _send(req,request)
    deadline=time.monotonic()+DOWNLOAD_SECONDS+100
    try:
        while True:
            try:
                data=_read(reply,MAX_REPLY)
                break
            except FileNotFoundError:
                require((folder/'online').is_file() and time.monotonic()<deadline,
                        'Drive照合の応答が途切れました。現在のランタイム内で照合セルを再実行してください。')
                time.sleep(0.08)
    finally:
        reply.unlink(missing_ok=True)
    if 'error' in data:
        raise CloudError(data['error'])
    return data['result']


def confirm(file_path, sha256, size):
    return _rpc('confirm',name=str(file_path),sha256=sha256,size=size)


def quota(required_bytes=1):
    return _rpc('quota',bytes=required_bytes)


def inventory():
    return _rpc('inventory')


def fetch(name, local_path, sha256, size):
    result=_rpc('fetch',name=str(name),sha256=sha256,size=size)
    token=result.get('payload','')
    require(re.fullmatch(r'[0-9a-f]{32}\.payload',token),'照合済みダウンロードを特定できません。')
    source=Path(os.environ[SOCKET_ENV])/token
    destination=Path(local_path)
    require(not destination.resolve().is_relative_to('/content/drive'),'ダウンロード先はColabローカルを指定してください。')
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_name(destination.name+'.'+secrets.token_hex(8)+'.part')
    try:
        with source.open('rb') as r, tmp.open('xb') as w:
            shutil.copyfileobj(r,w,length=4*2**20)
        with tmp.open('rb') as f:
            require(tmp.stat().st_size==size and hashlib.file_digest(f,'sha256').hexdigest()==sha256,
                    'ローカルに受け取ったファイルがGoogle側の確認結果と一致しません。')
        os.replace(tmp,destination)
    finally:
        tmp.unlink(missing_ok=True)
        source.unlink(missing_ok=True)
    return destination
