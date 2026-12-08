"""固定10000分子の検証。途中再開でき、既知の失敗を放置して計算を継続しない。"""
from pathlib import Path
from collections import Counter
import json,platform,time,traceback,zipfile
import numpy as np
import networkx as nx
from rdkit import rdBase
from .dataset_policy import make_dataset_spec
from .public_data import obtain_archive,read_records,write_json,file_hash,ARCHIVE,TARGETS
from .common_input import digest
from .molecule import Molecule
from .features import raw_features,fit_basis,GROUPS
from .descriptor import FrozenDescriptor,fit_from_cache,_policy
from .validation import validate_molecule,STRESS_LEVELS,TORSION_ANGLES_DEG
from .checkpoint import RecordStore

def protocol_identity(mode):
    if mode not in ('paper','smoke'):raise ValueError('modeはpaperまたはsmokeです。')
    root=Path(__file__).resolve().parent
    files=sorted([*root.glob('*.py'),root/'uncharacterized_official.txt'])
    return {'protocol':'TRACE3D_unified_descriptor_v1','mode':mode,
        'sources':{p.name:file_hash(p) for p in files},'archive':ARCHIVE,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,
            'rdkit':rdBase.rdkitVersion,'networkx':nx.__version__},
        'descriptor_policy':_policy(mode),'dataset_hash':make_dataset_spec()['dataset_spec_sha256'],
        'validation':{'raw_rtol':1e-10,'raw_atol':1e-10,'stress_levels':STRESS_LEVELS,
            'torsion_angles_deg':list(TORSION_ANGLES_DEG),'stop_on_first_failure':True},
        'property_model_training_included':False}

def _bundle(run_dir):
    target=run_dir/'TRACE3D_Validation_Return.zip'
    partial=target.with_suffix('.zip.partial')
    selected=[p for p in run_dir.glob('*.json')]
    selected += list((run_dir/'checkpoints'/'validation').glob('*.gz'))
    selected += list((run_dir/'checkpoints'/'validation').glob('*.json'))
    source_root=Path(__file__).resolve().parent
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for p in selected:z.write(p,str(p.relative_to(run_dir)))
        for p in sorted([*source_root.glob('*.py'),source_root/'uncharacterized_official.txt']):z.write(p,'trace3d_fixed/'+p.name)
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None:raise ValueError('返送用ZIPの整合性検査に失敗しました。')
    partial.replace(target)
    return target

def run(output_root,scratch_root,mode='paper',archive=None):
    started=time.monotonic();identity=protocol_identity(mode);fingerprint=digest(identity)
    output_root=Path(output_root);scratch_root=Path(scratch_root)
    run_dir=output_root/fingerprint[:20];local=scratch_root/fingerprint[:20]
    spec=make_dataset_spec();full_train=spec['splits_by_gdb_id']['train']
    if mode=='paper':
        ids=spec['gdb_ids'];train_ids=full_train;calibration_ids=train_ids[:1500]
    else:
        train_ids=full_train[:16];calibration_ids=train_ids
        regression_ids=[4,16,17,4015,9986,271,282,1642,1648,1670,4018,4019,4028,
            5804,6033,6059,6075,6170,6683,7326,7335,7375,7429,7602,7654,7657,8398,10239,10240,10276]
        ids=sorted(set(train_ids+regression_ids))
    stores=[];stage='initialization';active_gid=None;report=None;original_error=None;cleanup_errors=[]
    def save_diagnostic(name,value):
        # 保存先そのものの失敗で、計算中に起きた元の例外を隠さない。
        try:write_json(run_dir/name,value)
        except Exception as cleanup:
            cleanup_errors.append({'operation':'diagnostic_write','file':name,'reason':repr(cleanup)})
            print('診断の保存に失敗:',name,repr(cleanup),flush=True)
    def mark_cleanup_failure():
        if report is not None:
            report.update(status='failed',all_fixed_10000_validated=False,cleanup_errors=cleanup_errors)
            save_diagnostic('validation_summary.json',report)
    try:
        run_dir.mkdir(parents=True,exist_ok=True)
        # 再開開始後に前回の合格表示・古い返送ZIPを今回の結果と誤認しない。
        (run_dir/'TRACE3D_Validation_Return.zip').unlink(missing_ok=True)
        (run_dir/'failed_molecule.json').unlink(missing_ok=True)
        (run_dir/'validation_summary.json').unlink(missing_ok=True)
        report={'status':'running','mode':mode,'stage':stage,'protocol_hash':fingerprint,
            'n_expected':len(ids),'all_fixed_10000_validated':False,'property_training_run':False}
        write_json(run_dir/'validation_summary.json',report)
        # 初期metadataやローカル作業先の失敗も同じ診断経路で処理する。
        # これらをrunningの記録より先に書くと、再開失敗時に旧passedが残る。
        stage='initial_metadata'
        write_json(run_dir/'protocol.json',identity)
        write_json(run_dir/'dataset.json',{**spec,'execution_mode':mode,'execution_gdb_ids':ids,
            'fit_training_ids':train_ids,'calibration_ids':calibration_ids,'smoke_is_not_paper':mode=='smoke'})
        write_json(output_root/'latest.json',{'run_dir':str(run_dir.resolve()),'mode':mode,'protocol_hash':fingerprint})
        stage='local_workspace'
        local.mkdir(parents=True,exist_ok=True)
        stage='download'
        path=obtain_archive(scratch_root/'public_download',archive)
        stage='parse_qm9'
        records=read_records(path,ids)
        target_table={'target_names':list(TARGETS),'gdb_ids':ids,'Y':[records[g]['targets'] for g in ids],
            'note':'公開QM9の元の単位・値。学習や原子参照エネルギーの補正は未実施。'}
        target_table['sha256']=digest(target_table);write_json(run_dir/'targets.json',target_table)
        context={'protocol_hash':fingerprint,'dataset_hash':spec['dataset_spec_sha256'],'mode':mode,'execution_ids':ids}
        stage='input_checkpoint'
        inputs=RecordStore(run_dir/'checkpoints',local,'inputs',context,ids);stores.append(inputs)
        stage='input_validation';n_multi=0
        for index,gid in enumerate(ids,1):
            active_gid=gid
            record_hash=digest(records[gid])
            if gid not in inputs:
                mol,audit=Molecule.from_record(records[gid])
                inputs.put(gid,{'record_hash':record_hash,'molecule':mol.to_dict(),'audit':audit})
            row=inputs.get(gid)
            if row['record_hash']!=record_hash:raise ValueError('保存入力と公開レコードが一致しません。')
            mol=Molecule.from_dict(row['molecule']);n_multi+=int(len(mol.members)>1)
            if index%500==0 or index==len(ids):print(f'共通入力 {index}/{len(ids)}、複数割当 {n_multi}',flush=True)
        active_gid=None
        inputs.flush()
        write_json(run_dir/'input_summary.json',{'status':'passed','n_molecules':len(ids),'n_mapping_ensembles':n_multi,
            'unresolved':0,'official_excluded_overlap':0,'all_coordinates_preserved':True})
        def molecule(gid):
            nonlocal active_gid
            previous=active_gid;active_gid=gid
            value=Molecule.from_dict(inputs.get(gid)['molecule'])
            active_gid=previous
            return value
        stage='basis_fit'
        calibration_hashes=[]
        for gid in calibration_ids:
            active_gid=gid
            calibration_hashes.append(inputs.get(gid)['molecule']['input_hash'])
        active_gid=None
        basis_context={'protocol_hash':fingerprint,'calibration_ids':calibration_ids,'input_hashes':calibration_hashes}
        basis_path=run_dir/'basis.json'
        if basis_path.exists():
            saved=json.loads(basis_path.read_text());saved_hash=saved.pop('artifact_sha256',None)
            if saved_hash!=digest(saved) or saved['context']!=basis_context:raise ValueError('保存済み基底の識別情報が一致しません。')
            basis=saved['basis']
        else:
            print(f'訓練{len(calibration_ids)}分子から距離・角度基底を構築します。',flush=True)
            basis=fit_basis(molecule(g) for g in calibration_ids)
            saved={'context':basis_context,'basis':basis};saved['artifact_sha256']=digest(saved);write_json(basis_path,saved)
        raw_context={**context,'basis_hash':digest(basis)}
        stage='raw_checkpoint'
        raw_store=RecordStore(run_dir/'checkpoints',local,'raw_features',raw_context,ids);stores.append(raw_store)
        stage='raw_features'
        for index,gid in enumerate(ids,1):
            active_gid=gid
            if gid not in raw_store:
                mol=molecule(gid);values=raw_features(mol,basis)
                raw_store.put(gid,{'input_hash':mol.input_hash,'basis_hash':digest(basis),'values':values})
            row=raw_store.get(gid)
            if row['input_hash']!=inputs.get(gid)['molecule']['input_hash'] or row['basis_hash']!=digest(basis):
                raise ValueError('raw特徴cacheの入力・基底が一致しません。')
            if index%100==0 or index==len(ids):print(f'9群のraw記述子 {index}/{len(ids)}',flush=True)
        active_gid=None
        raw_store.flush()
        stage='column_selection_and_scaling'
        schema_path=run_dir/'descriptor_schema.json'
        if schema_path.exists():
            descriptor=FrozenDescriptor.load(schema_path)
            if descriptor.dataset_hash!=spec['dataset_spec_sha256'] or descriptor.basis_hash!=digest(basis) or descriptor.mode!=mode:
                raise ValueError('保存済み記述子定義の入力・基底・用途が一致しません。')
        else:
            print('訓練集合だけで列選択と標準化を確定します。',flush=True)
            def load_raw(gid):
                nonlocal active_gid
                previous=active_gid;active_gid=gid
                value=raw_store.get(gid)['values']
                active_gid=previous
                return value
            descriptor=fit_from_cache(train_ids,load_raw,basis,
                spec['dataset_spec_sha256'],mode=mode,calibration_ids=calibration_ids)
            descriptor.save(schema_path)
        print('固定長の次元:',len(descriptor.names),'群ごとの列数:',{g:len(descriptor.groups[g]) for g in GROUPS},flush=True)
        validation_context={**context,'schema_hash':descriptor.schema_hash}
        stage='validation_checkpoint'
        validation=RecordStore(run_dir/'checkpoints',local,'validation',validation_context,ids);stores.append(validation)
        stage='molecule_validation'
        for index,gid in enumerate(ids,1):
            active_gid=gid
            if gid not in validation:
                result=validate_molecule(molecule(gid),records[gid],descriptor)
                validation.put(gid,result)
            result=validation.get(gid)
            if result['status']!='passed':
                raise ValueError(f'GDB{gid}が全raw/最終列/変形検証に不合格です。後続の重い計算を停止しました。')
            if index%25==0 or index==len(ids):print(f'固定定義の検証 {index}/{len(ids)} 合格',flush=True)
        active_gid=None
        validation.flush()
        if set(validation.keys())!=set(ids):raise ValueError('全分子の検証結果が揃っていません。')
        stage='export'
        x_path=run_dir/'features_raw_float64.npy'
        if not x_path.exists():
            partial=x_path.with_suffix('.npy.partial')
            matrix=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float64,shape=(len(ids),len(descriptor.names)))
            for index,gid in enumerate(ids):
                active_gid=gid
                matrix[index]=descriptor.project(raw_store.get(gid)['values'])
            active_gid=None
            matrix.flush();del matrix;partial.replace(x_path)
        else:
            matrix=np.load(x_path,mmap_mode='r',allow_pickle=False)
            if matrix.shape!=(len(ids),len(descriptor.names)) or matrix.dtype!=np.float64:raise ValueError('保存特徴配列の形または精度が異なります。')
            # 再開時も内容を現在の選択列と行ごとに照合する。
            for index,gid in enumerate(ids):
                active_gid=gid
                if not np.array_equal(matrix[index],descriptor.project(raw_store.get(gid)['values'])):raise ValueError('保存特徴配列の内容が一致しません。')
            active_gid=None
            del matrix
        counts=0
        for gid in ids:
            active_gid=gid
            counts+=validation.get(gid)['n_checks']
        active_gid=None
        report={'status':'passed','mode':mode,'n_expected':len(ids),'n_validated':len(ids),'n_checks':counts,
            'all_fixed_10000_validated':mode=='paper' and len(ids)==10000,'property_training_run':False,
            'n_features':len(descriptor.names),'group_counts':{g:len(descriptor.groups[g]) for g in GROUPS},
            'n_mirror_odd_columns':sum('|weighted_sin' in n for n in descriptor.names),
            'schema_hash':descriptor.schema_hash,'protocol_hash':fingerprint,
            'feature_matrix_sha256':file_hash(x_path),'dataset_hash':spec['dataset_spec_sha256'],
            'elapsed_seconds':time.monotonic()-started,
            'limitation':'記述子・入力・実装の検証。物性予測精度、全stress曲線、比較手法の学習、scalar予測の鏡映整合性は別段階。'}
        write_json(run_dir/'validation_summary.json',report)
    except Exception as exc:
        original_error=exc
        for index,store in enumerate(stores):
            try:store.flush()
            except Exception as cleanup:cleanup_errors.append({'operation':'flush','store_index':index,'reason':repr(cleanup)})
        report={'status':'failed','mode':mode,'stage':stage,'reason':type(exc).__name__+': '+str(exc),
            'gdb_id':active_gid,'exception_type':type(exc).__name__,
            'traceback':traceback.format_exc(),'protocol_hash':fingerprint,'all_fixed_10000_validated':False,
            'property_training_run':False,'elapsed_seconds':time.monotonic()-started,'cleanup_errors':cleanup_errors}
        if active_gid is not None:
            failure={'status':'failed','stage':stage,'gdb_id':active_gid,
                'exception_type':type(exc).__name__,'reason':str(exc),'traceback':report['traceback']}
            # validate_moleculeの詳細結果があれば、その内容も残す。
            if stage=='molecule_validation' and 'result' in locals() and isinstance(result,dict) and result.get('gdb_id')==active_gid:
                failure['validation_result']=result
            save_diagnostic('failed_molecule.json',failure)
        save_diagnostic('validation_summary.json',report)
        raise
    finally:
        for index,store in enumerate(stores):
            try:store.close()
            except Exception as cleanup:cleanup_errors.append({'operation':'close','store_index':index,'reason':repr(cleanup)})
        if cleanup_errors:
            mark_cleanup_failure()
        try:
            return_zip=_bundle(run_dir)
            print('結果:',run_dir,'返送用ZIP:',return_zip,flush=True)
        except Exception as cleanup:
            cleanup_errors.append({'operation':'return_zip','reason':repr(cleanup)})
            mark_cleanup_failure()
            print('返送ZIPを作成できませんでした。保存先:',run_dir,'理由:',repr(cleanup),flush=True)
        if cleanup_errors and original_error is None:
            raise RuntimeError('計算後の保存処理に失敗しました: '+str(cleanup_errors))
    return report,run_dir
