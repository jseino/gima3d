"""五物性の独立学習を段階ごとに実行し、返送用の軽量成果物をまとめる。"""
from pathlib import Path
import argparse, copy, json, traceback, zipfile
import numpy as np
from .core import prepare_run, write_json, read_json, sha_file

def target_context(ctx, target):
    if target not in ctx['target_names']:raise ValueError('設定に含まれない物性です: '+target)
    j=ctx['target_names'].index(target)
    out=dict(ctx)
    for key in ('y','Y'):out[key]=np.asarray(ctx[key])[:,j:j+1]
    for key in ('y_mean','y_scale'):out[key]=np.asarray(ctx[key])[j:j+1]
    for key in ('target_names','target_units'):out[key]=[ctx[key][j]]
    out['manifest']=copy.deepcopy(ctx['manifest'])
    out['manifest'].update(target_names=out['target_names'],target_units=out['target_units'],
        y_mean=out['y_mean'].tolist(),y_scale=out['y_scale'].tolist(),learning_scope='independent_single_target')
    return out

def make_return_zip(run_dir):
    run_dir=Path(run_dir); paths=[]
    for p in sorted(run_dir.rglob('*')):
        if not p.is_file() or p.name.endswith('.partial'):continue
        rel=p.relative_to(run_dir)
        if 'feature_cache' in rel.parts or 'checkpoints' in rel.parts:continue
        if p.suffix in ('.json','.csv','.html','.png','.svg','.md','.py') or p.name=='predictions.npz':
            paths.append(p)
    inventory={'files':[{'path':str(p.relative_to(run_dir)),'size':p.stat().st_size,'sha256':sha_file(p)} for p in paths if p.name!='return_inventory.json'],
        'omitted':'Model weights, transformed feature caches, original 10,000-row feature matrix remain in the results/input folders.'}
    write_json(run_dir/'return_inventory.json',inventory)
    paths=[p for p in paths if p.name!='return_inventory.json']+[run_dir/'return_inventory.json']
    dest=run_dir/'TRACE3D_Paper5_Return.zip';tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:z.write(p,p.relative_to(run_dir))
    tmp.replace(dest)
    print('返送用ZIP:',dest,flush=True)
    return dest

def execute(stage,input_dir,output_root,local_root,config,only_targets=None):
    ctx,run_dir=prepare_run(input_dir,output_root,local_root,config)
    targets=list(only_targets or ctx['target_names'])
    if not targets or len(set(targets))!=len(targets) or any(t not in ctx['target_names'] for t in targets):raise ValueError('実行物性の指定が不正です。')
    root=Path(__file__).resolve().parent.parent
    for folder in ('trace3d_next','trace3d_fixed'):
        for p in (root/folder).glob('*'):
            if p.suffix in ('.py','.txt'):
                d=run_dir/'source'/folder/p.name;d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes(p.read_bytes())
    write_json(run_dir/'paper_config.json',config)
    marker=run_dir/'stages'/(stage+'.json')
    write_json(marker,{'status':'running','stage':stage,'targets_requested':targets})
    try:
        if stage not in ('preflight','report'):
            prior=run_dir/'stages/preflight.json'
            if not prior.is_file() or read_json(prior).get('status')!='passed':
                raise RuntimeError('同じ入力・設定・実装・計算環境でのpreflightを先に完了してください。')
        if stage=='preflight':
            from .runtime_check import check_runtime
            check_runtime(ctx,run_dir,config)
            if config.get('stress',{}).get('enabled',True):
                from .stress import preflight_stress
                preflight_stress(ctx,run_dir,config)
            print('主対象:',', '.join(ctx['target_names']),flush=True)
            print('分割: train 8000 / validation 1000 / test 1000、9群の列定義は固定。',flush=True)
            print('予測: 5物性 × 3学習器 × 5 seed = 75 fits。群除去: 5 × 9 × 5 = 225 fits。',flush=True)
            result={'status':'passed','learning':'independent_single_target','targets':ctx['target_names'],
                'feature_recalculation':False,'full_cross_descriptor_benchmark_included':False}
        elif stage in ('prediction','ablation'):
            from .train import run_training,run_ablation
            fn=run_training if stage=='prediction' else run_ablation
            result={}
            for target in targets:
                print(f'\n{stage}: {target}',flush=True)
                result[target]=fn(target_context(ctx,target),run_dir/'targets'/target,config)['status']
        elif stage=='stress':
            if not config.get('stress',{}).get('enabled',True):raise ValueError('stress.enabled=Falseです。')
            from .stress import run_stress
            result=run_stress(ctx,run_dir,config,predictor=None)
        elif stage=='report':
            from .report import run_report
            result=run_report(run_dir,config)
        else:raise ValueError('未知の段階: '+stage)
        write_json(marker,{'status':'passed','stage':stage,'targets_requested':targets,
            'all_configured_targets_requested':set(targets)==set(ctx['target_names']),
            'result_summary':result if stage not in ('stress','report') else {'status':result.get('status','completed')}})
    except BaseException as exc:
        write_json(marker,{'status':'failed','stage':stage,'targets_requested':targets,
            'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        make_return_zip(run_dir)
    return run_dir

def main():
    p=argparse.ArgumentParser(description='TRACE-3D paper five-target validation')
    p.add_argument('--stage',required=True,choices=['preflight','prediction','ablation','stress','report'])
    for flag in ('input-dir','output-root','local-root','config'):p.add_argument('--'+flag,required=True)
    p.add_argument('--targets',nargs='+',help='この呼び出しで実行する設定内の物性。既定は5物性すべて。')
    a=p.parse_args()
    execute(a.stage,a.input_dir,a.output_root,a.local_root,read_json(a.config),a.targets)

if __name__=='__main__':main()
