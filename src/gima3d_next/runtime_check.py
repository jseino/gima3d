"""長い学習前に、実際のデバイス・入力幅で合成データの最小動作を確認する。"""
import numpy as np
from .core import write_json

def check_runtime(ctx,run_dir,config):
    from .train import _configuration,_runtime,_torch_setup,_new_network,_mirror
    cfg=_configuration(config);runtime=_runtime(cfg)
    rng=np.random.default_rng(117)
    x=rng.normal(size=(16,ctx['X'].shape[1])).astype(np.float64)
    target=rng.normal(size=(16,1)).astype(np.float32)
    tiny=dict(ctx,Y=target)
    checks={};columns=list(range(x.shape[1]))
    for family in cfg['models']:
        if family in ('residual_flat','residual_block','mlp'):
            torch=_torch_setup(11,runtime['device'])
            model=_new_network(tiny,family,columns,cfg['nn'],runtime['device'])
            opt=torch.optim.Adam(model.parameters(),lr=cfg['nn']['learning_rate'],foreach=False)
            a=torch.as_tensor(x.astype(np.float32),device=runtime['device'])
            b=torch.as_tensor(_mirror(x,ctx['mirror_signs'],ctx['mirror_offset']).astype(np.float32),device=runtime['device'])
            y=torch.as_tensor(target,device=runtime['device'])
            loss=((.5*(model(a)+model(b))-y)**2).mean()
            if not bool(torch.isfinite(loss)):raise ValueError('事前動作確認のNN損失が非有限です。')
            loss.backward();opt.step()
            if not all(bool(torch.isfinite(v).all()) for v in model.parameters()):raise ValueError('NN更新後の値が非有限です。')
            checks[family]={'status':'passed','n_parameters':sum(p.numel() for p in model.parameters()),'device':runtime['device']}
            del model,opt,a,b,y,loss
            if runtime['device']=='cuda':torch.cuda.empty_cache()
        elif family=='xgboost':
            import xgboost as xgb
            data=xgb.DMatrix(x,label=target)
            model=xgb.train({'objective':'reg:squarederror','tree_method':'hist','device':runtime['device'],
                'max_depth':2,'nthread':cfg['xgboost']['nthread'],'seed':11},data,num_boost_round=2)
            if not np.isfinite(model.predict(data)).all():raise ValueError('事前動作確認の木モデル出力が非有限です。')
            checks[family]={'status':'passed','device':runtime['device']}
    result={'status':'passed','synthetic_only':True,'n_rows':16,'n_features':x.shape[1],
        'same_network_width_depth_groups_as_paper':True,'checks':checks,
        'interpretation':'Runtime smoke only; no QM9 accuracy estimate and no retained trained model.'}
    write_json(run_dir/'runtime_smoke.json',result)
    return result
