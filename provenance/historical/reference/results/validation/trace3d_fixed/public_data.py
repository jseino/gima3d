"""公式公開アーカイブだけを入力とする。既存Driveファイルへの依存はない。"""
from pathlib import Path
import hashlib,tarfile,urllib.request,json,uuid
import numpy as np

ARCHIVE={'url':'https://ndownloader.figshare.com/files/3195389','filename':'dsgdb9nsd.xyz.tar.bz2',
    'bytes':86144227,'sha256':'3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c'}
TARGETS=('A','B','C','mu','alpha','homo','lumo','gap','r2','zpve','U0','U','H','G','Cv')

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def obtain_archive(directory,archive=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=Path(archive) if archive else directory/ARCHIVE['filename']
    diagnostic_path=directory/(ARCHIVE['filename']+'.download_diagnostic.json')
    diagnostic={'url':ARCHIVE['url'],'managed_download':archive is None,
        'archive_path':str(path),'expected_bytes':ARCHIVE['bytes'],
        'expected_sha256':ARCHIVE['sha256']}

    def valid(candidate):
        return candidate.is_file() and candidate.stat().st_size==ARCHIVE['bytes'] and file_hash(candidate)==ARCHIVE['sha256']

    def save_diagnostic():
        # 診断の保存に失敗しても、元の通信・整合性エラーを隠さない。
        try:write_json(diagnostic_path,diagnostic)
        except OSError as exc:print('ダウンロード診断を保存できません:',str(exc),flush=True)

    if path.exists():
        if valid(path):return path
        diagnostic.update(status='invalid_existing_archive')
        if archive is not None:
            save_diagnostic()
            raise ValueError('指定されたQM9アーカイブのサイズまたはSHA256が一致しません。指定ファイルは変更していません。')
        quarantine=path.with_name(path.name+'.corrupt.'+uuid.uuid4().hex)
        path.replace(quarantine)
        diagnostic['quarantined_archive']=str(quarantine)
        print('破損した取得済みQM9を隔離し、公式データを再取得します。',flush=True)
    elif archive is not None:
        diagnostic.update(status='specified_archive_missing')
        save_diagnostic()
        raise FileNotFoundError('指定されたQM9アーカイブが見つかりません。指定パスへの自動ダウンロードは行いません。')
    part=path.with_suffix(path.suffix+'.partial')
    try:
        print('公式QM9アーカイブをダウンロードしています。',flush=True)
        request=urllib.request.Request(ARCHIVE['url'],headers={'User-Agent':'TRACE3D-fixed-protocol/1.0'})
        with urllib.request.urlopen(request,timeout=60) as src,part.open('wb') as dst:
            for chunk in iter(lambda:src.read(1024*1024),b''):dst.write(chunk)
        if not valid(part):
            raise ValueError('ダウンロードしたQM9アーカイブのサイズまたはSHA256が一致しません。正式ファイルへの置換は行っていません。')
        # 完全性を確認したデータだけを正式なcache名にする。
        part.replace(path)
        diagnostic.update(status='verified',actual_bytes=path.stat().st_size,actual_sha256=ARCHIVE['sha256'])
        save_diagnostic()
    except Exception as exc:
        diagnostic.update(status='download_failed',reason=type(exc).__name__+': '+str(exc),
            partial_path=str(part),partial_bytes=part.stat().st_size if part.is_file() else None)
        save_diagnostic()
        raise
    return path

def read_records(archive,gdb_ids):
    wanted=set(map(int,gdb_ids));records={}
    with tarfile.open(archive,'r:bz2') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.xyz'):continue
            lines=tar.extractfile(member).read().decode().strip().splitlines()
            fields=lines[1].replace('*^','e').split();gid=int(fields[1])
            if gid not in wanted:continue
            if gid in records:raise ValueError('QM9のGDB IDが重複しています。')
            n=int(lines[0]);atoms=[row.replace('*^','e').split() for row in lines[2:n+2]]
            smiles=lines[n+3].split()
            record={'gdb_id':gid,'elements':[a[0] for a in atoms],
                'xyz':[[float(v) for v in a[1:4]] for a in atoms],
                'targets':[float(v) for v in fields[2:17]],
                'smiles_original':smiles[0],'smiles_optimized':smiles[1]}
            if not np.isfinite(record['xyz']).all() or len(record['targets'])!=15 or not np.isfinite(record['targets']).all():
                raise ValueError('公開QM9の座標・目的値が不正です。')
            records[gid]=record
            if len(records)==len(wanted):break
    if set(records)!=wanted:raise ValueError('選定した全分子を取得できません。')
    return records

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+'.partial')
    part.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    part.replace(path)
