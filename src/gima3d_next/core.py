"""確認済みデータだけを読み込む。記述子の再fitや元構造の再計算はしない。"""
from pathlib import Path
import os,json,hashlib,platform,shutil,csv
import numpy as np

VERSION='2.1.0'
TARGETS=['mu','alpha','gap','U0','Cv']
HARTREE_TO_EV=27.211386245988
ATOMREF_EV={'H':-13.61312172,'C':-1029.86312267,'N':-1485.30251237,'O':-2042.61123593,'F':-2713.48485589}
EXPECTED_TARGETS_HASH='5143bb2210868f9efdad0309edea5648f83563dad29b7105b04410b839bc8b13'
SOURCE_TARGET_ORDER=['A','B','C','mu','alpha','homo','lumo','gap','r2','zpve','U0','U','H','G','Cv']
UNITS={'mu':'D','alpha':'Bohr^3','homo':'Hartree','lumo':'Hartree','gap':'meV',
 'r2':'Bohr^2','zpve':'Hartree','U0':'meV','U':'Hartree','H':'Hartree','G':'Hartree','Cv':'cal/(mol K)'}

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def expected_input_identity(config=None):
    """明示した入力種別の出典を保持する。既定のnative検査は変更しない。"""
    from gima3d.paper_input import expected_input_contract
    return expected_input_contract(config)


EXPECTED = expected_input_identity()


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    p=path.with_name(path.name+'.partial')
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');p.replace(path)

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def copy_verified(source,destination,expected):
    source=Path(source);destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if not source.is_file():raise FileNotFoundError('検証済み特徴行列がありません。返送ZIPだけでは実行できません: '+str(source))
    # 元ファイルを毎回照合し、別の入力を既存cacheで隠さない。
    if sha_file(source)!=expected:raise ValueError('Drive上の特徴行列SHA256が、合格済みの値と一致しません。')
    if destination.exists() and sha_file(destination)==expected:return destination
    p=destination.with_name(destination.name+'.partial')
    with source.open('rb') as a,p.open('wb') as b:
        for chunk in iter(lambda:a.read(1024*1024),b''):b.write(chunk)
    if sha_file(p)!=expected:raise ValueError('特徴行列のローカルコピーが一致しません。')
    p.replace(destination);return destination

def load_context(input_dir,local_root,config):
    from gima3d.input_validation import verify_native_input
    from gima3d.paper_input import (input_kind, verify_paper_input,
                                    load_runtime_descriptor, adapter_receipt)
    from gima3d_fixed.dataset_policy import make_dataset_spec
    from gima3d_fixed.descriptor import FrozenDescriptor
    from gima3d_fixed.features import GROUPS,mirror_sign
    import networkx
    from rdkit import rdBase
    input_dir=Path(input_dir);local_root=Path(local_root);local_root.mkdir(parents=True,exist_ok=True)
    # 元入力を現行の実行記録へ変更しない。明示された各形式の検査を先に行う。
    kind=input_kind(config)
    verified=(verify_paper_input(input_dir) if kind=='historical-paper'
              else verify_native_input(input_dir))
    expected=expected_input_identity(config)
    metadata={}
    for n in ['validation_summary','protocol','dataset','descriptor_schema','basis','targets','input_summary']:
        p=input_dir/(n+'.json')
        if not p.is_file():raise FileNotFoundError('前段の結果フォルダをINPUT_DIRに指定してください。不足: '+str(p))
        metadata[n]=read_json(p)
    summary=metadata['validation_summary'];protocol=metadata['protocol'];dataset=metadata['dataset'];schema=metadata['descriptor_schema']
    if not(summary.get('status')=='passed' and summary.get('mode')=='paper' and summary.get('all_fixed_10000_validated') is True and summary.get('n_validated')==10000 and summary.get('n_features')==2756):
        raise ValueError('固定10,000分子・2,756列の合格結果ではありません。smoke結果は使用できません。')
    for key,value in expected.items():
        if summary.get(key)!=value:raise ValueError('指定した入力種別の固定出典と識別情報が異なります: '+key)
    if digest(protocol)!=expected['protocol_hash']:raise ValueError('protocol.jsonのハッシュ不一致')
    observed={'numpy':np.__version__,'networkx':networkx.__version__,'rdkit':rdBase.rdkitVersion}
    if any(value!=protocol['environment'].get(key) for key,value in observed.items()):
        raise ValueError('記述子計算ライブラリの版が合格時と異なります。Notebookの環境準備を再実行してください。')
    spec=make_dataset_spec()
    if any(dataset.get(k)!=v for k,v in spec.items()):raise ValueError('分子集合または分割が確定版と一致しません。')
    if dataset.get('execution_gdb_ids')!=spec['gdb_ids'] or dataset.get('execution_mode')!='paper':raise ValueError('実行行順が違います。')
    if dataset.get('fit_training_ids')!=spec['splits_by_gdb_id']['train'] or dataset.get('calibration_ids')!=spec['splits_by_gdb_id']['train'][:1500]:raise ValueError('訓練・基底構築IDが違います。')
    if metadata['input_summary'].get('official_excluded_overlap')!=0 or metadata['input_summary'].get('unresolved')!=0:raise ValueError('前段の共通入力が未解決です。')
    if kind=='native':
        code_root=Path(__file__).resolve().parent.parent/'gima3d_fixed'
        for name,source_hash in protocol['sources'].items():
            if Path(name).name!=name or sha_file(code_root/name)!=source_hash:raise ValueError('元の記述子実装と一致しません: '+name)
        descriptor=FrozenDescriptor.from_dict(schema)
        if descriptor.schema_hash!=expected['schema_hash']:raise ValueError('固定列定義が違います。')
    else:
        # schemaの原本は保持し、GIMAオブジェクトだけをメモリ上で作る。
        descriptor=load_runtime_descriptor(schema)
    if schema['schema_hash']!=expected['schema_hash'] or descriptor.dataset_hash!=expected['dataset_hash']:raise ValueError('固定列定義が違います。')
    basis=metadata['basis'];b=dict(basis);bh=b.pop('artifact_sha256',None)
    if digest(b)!=bh or basis['basis']!=schema['basis'] or digest(basis['basis'])!=schema['basis_hash']:raise ValueError('基底の整合性に問題があります。')
    if schema['train_ids']!=dataset['fit_training_ids'] or schema['calibration_ids']!=dataset['calibration_ids'] or schema['targets_used'] is not False:raise ValueError('fit条件が異なります。')
    targets=metadata['targets'];t=dict(targets);th=t.pop('sha256',None)
    if digest(t)!=th or th!=EXPECTED_TARGETS_HASH or targets['gdb_ids']!=dataset['execution_gdb_ids'] or targets['target_names']!=SOURCE_TARGET_ORDER:raise ValueError('物性値の識別情報または行順が違います。')
    names=list(config.get('targets',TARGETS))
    if not names or len(set(names))!=len(names) or any(n not in TARGETS for n in names):raise ValueError('学習対象の指定が不正です。')
    Yall=np.asarray(targets['Y'],dtype=np.float64)
    if Yall.shape!=(10000,15) or not np.isfinite(Yall).all():raise ValueError('物性値の形状・有限性が不正です。')
    y=Yall[:,[targets['target_names'].index(n) for n in names]].copy()
    target_transform={'gap':'QM9_Hartree_times_27211.386245988',
        'U0':'1000*(QM9_U0_Hartree*27.211386245988-sum_atomic_reference_eV)',
        'atomic_reference_eV':ATOMREF_EV,'fitted_on_targets':False}
    if 'gap' in names:y[:,names.index('gap')]*=HARTREE_TO_EV*1000
    if 'U0' in names:
        from .stress import read_saved_inputs
        context={'protocol_hash':summary['protocol_hash'],'dataset_hash':summary['dataset_hash'],
            'mode':'paper','execution_ids':dataset['execution_gdb_ids']}
        saved,atomic_audit=read_saved_inputs(input_dir,dataset['execution_gdb_ids'],context,input_kind=kind)
        atom_sum=[]
        for gid in dataset['execution_gdb_ids']:
            molecule=saved[gid]['molecule']; payload=dict(molecule); mh=payload.pop('serialization_sha256')
            if digest(payload)!=mh or molecule['gdb_id']!=gid:raise ValueError('U0補正用の元素情報が一致しません。')
            atom_sum.append(sum(ATOMREF_EV[e] for e in molecule['elements']))
        y[:,names.index('U0')]=(y[:,names.index('U0')]*HARTREE_TO_EV-np.asarray(atom_sum))*1000
        target_transform['atomic_counts_input_audit']=atomic_audit
        del saved
    rows={gid:i for i,gid in enumerate(dataset['execution_gdb_ids'])}
    splits={k:np.asarray([rows[g] for g in ids],dtype=np.int64) for k,ids in spec['splits_by_gdb_id'].items()}
    for key,n in [('train',8000),('valid',1000),('test',1000)]:
        if len(splits[key])!=n:raise ValueError('分割数が異なります。')
    matrix_path=copy_verified(input_dir/'features_raw_float64.npy',local_root/'validated_matrix'/expected['feature_matrix_sha256']/'features_raw_float64.npy',expected['feature_matrix_sha256'])
    raw=np.load(matrix_path,mmap_mode='r',allow_pickle=False)
    if raw.shape!=(10000,2756) or raw.dtype!=np.float64:raise ValueError('特徴行列の形状・dtypeが違います。')
    mean=np.asarray(schema['mean'],dtype=np.float64);scale=np.asarray(schema['scale'],dtype=np.float64)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('固定標準化係数が不正です。')
    X=np.empty(raw.shape,dtype=np.float64)
    for start in range(0,len(raw),512):
        block=np.asarray(raw[start:start+512]);z=(block-mean)/scale
        if not np.isfinite(block).all() or not np.isfinite(z).all():raise ValueError('特徴行列に非有限値があります。')
        X[start:start+512]=z
    if not np.isfinite(X).all():raise ValueError('標準化特徴値が非有限です。')
    train=splits['train'];y_mean=y[train].mean(axis=0);y_scale=y[train].std(axis=0,ddof=0)
    if not np.isfinite(y_scale).all() or np.any(y_scale<=0):raise ValueError('目的変数の訓練分散がゼロまたは非有限です。')
    Y=((y-y_mean)/y_scale).astype(np.float32)
    signs=np.asarray([mirror_sign(name) for name in schema['names']],dtype=np.float64)
    offset=(signs-1)*mean/scale
    if int((signs<0).sum())!=100:raise ValueError('鏡映奇成分数が確定版と違います。')
    groups={g:np.flatnonzero([name.split('::',1)[0]==g for name in schema['names']]).tolist() for g in GROUPS}
    if {g:len(v) for g,v in groups.items()}!=summary['group_counts']:raise ValueError('9群の列割当が違います。')
    if config.get('stress',{}).get('enabled',True):
        p=input_dir/'checkpoints/inputs/manifest.json'
        if not p.is_file():raise FileNotFoundError('stress評価には元の結果フォルダ内のcheckpoints/inputsも必要です。')
        manifest=read_json(p)
        if manifest.get('context',{}).get('protocol_hash')!=summary['protocol_hash'] or manifest.get('gdb_ids')!=dataset['execution_gdb_ids']:
            raise ValueError('保存入力のmanifestが対象と一致しません。')
        for i in range((10000+manifest['chunk_size']-1)//manifest['chunk_size']):
            if not (p.parent/f'chunk_{i:06d}.json.gz').is_file():raise FileNotFoundError('保存入力のチャンクが不足しています: '+str(i))
    receipt={'version':VERSION,'input_kind':kind,'source':dict(expected),'targets_sha256':EXPECTED_TARGETS_HASH,'n_molecules':10000,'n_features':2756,
        'target_names':names,'target_units':[UNITS[n] for n in names],'y_mean':y_mean.tolist(),'y_scale':y_scale.tolist(),
        'target_scaler_fit':'training8000_only','input_dir':str(input_dir.resolve()),'group_counts':summary['group_counts'],
        'reflection_policy':'mean_of_f(z)_and_f(sign*z+(sign-1)*feature_mean/feature_scale)',
        'target_transform':target_transform,
        'energies':'gap_meV; U0_atom_reference_corrected_meV_as_paper',
        'schema_full_dataset_validation_passed':'fit_time_snapshot_false; final_outcome_verified_by_bound_validation_summary'}
    if kind=='historical-paper':
        receipt['input_adapter']=adapter_receipt(verified,schema,descriptor)
    return dict(X=X,raw_X=raw,Y=Y,y=y,y_mean=y_mean,y_scale=y_scale,mean=mean,scale=scale,
        mirror_signs=signs,mirror_offset=offset,groups=groups,splits=splits,gdb_ids=dataset['execution_gdb_ids'],
        target_names=names,target_units=[UNITS[n] for n in names],manifest=receipt,input_dir=input_dir,
        local_root=local_root,descriptor=descriptor,schema=schema,summary=summary,protocol=protocol,dataset=dataset,
        input_kind=kind)

def runtime_identity():
    import torch,sklearn,xgboost,networkx
    from rdkit import rdBase
    return {'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
        'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'rdkit':rdBase.rdkitVersion,'networkx':networkx.__version__,
        'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
        'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def run_identity(config):
    from gima3d.paper_input import input_kind,current_source_hashes
    return {'version':VERSION,'input_kind':input_kind(config),'source_results':expected_input_identity(config),
        'targets_sha256':EXPECTED_TARGETS_HASH,'config':config,'software':runtime_identity(),
        'source_hashes':current_source_hashes()}

def prepare_run(input_dir,output_root,local_root,config):
    if not isinstance(config,dict):raise TypeError('設定はJSON objectにしてください。')
    identity=run_identity(config);rid=digest(identity);run_dir=Path(output_root)/rid[:20]
    run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'run_identity.json').exists() and read_json(run_dir/'run_identity.json')!=identity:raise ValueError('出力先の実行定義が異なります。')
    write_json(run_dir/'run_identity.json',identity)
    ctx=load_context(input_dir,local_root,config)
    ctx['run_identity']=identity;ctx['run_hash']=rid
    write_json(run_dir/'input_receipt.json',ctx['manifest'])
    write_json(Path(output_root)/'latest_stage2.json',{'run_dir':str(run_dir.resolve()),'run_hash':rid})
    print('入力確認済み: 10,000分子・2,756列・9群。記述子の再fitは行いません。',flush=True)
    print('今回の結果フォルダ:',run_dir,flush=True)
    return ctx,run_dir
