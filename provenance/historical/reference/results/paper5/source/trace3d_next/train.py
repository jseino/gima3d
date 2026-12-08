"""保存済みの固定長特徴からの物性予測、群除去再学習、再開処理。

モデル選択は検証集合の正規化MSEだけで固定し、その後でテストを評価する。
鏡映奇成分を残したまま、元構造と鏡映構造の予測の平均を使う。
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import time

import numpy as np


DEFAULTS = {
    'models': ['xgboost', 'residual_flat', 'residual_block'],
    'seeds': [11, 22, 33, 42, 55],
    'ablation_family': 'residual_block',
    'device': 'auto',
    'ridge': {'alphas': [0.1, 1.0, 10.0, 100.0]},
    'xgboost': {'max_rounds': 6000, 'learning_rate': 0.02, 'max_depth': 8,
                'subsample': 0.90, 'colsample_bytree': 0.85, 'early_stopping_rounds': 250,
                'min_child_weight': 2.0, 'reg_alpha': 1e-4, 'reg_lambda': 1.0, 'nthread': 2},
    'nn': {'max_epochs': 800, 'patience': 80, 'batch_size': 128,
           'learning_rate': 7.5e-4, 'weight_decay': 1e-6, 'dropout': 0.08,
           'depth': 6, 'width': 512, 'group_width': 64, 'min_delta': 1e-7,
           'eta_min': 1e-7, 'gradient_clip': 1.0,
           'predict_batch_size': 512, 'checkpoint_every': 5},
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _write_json(path, value):
    _atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode())


def _write_npz(path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    _atomic_bytes(path, buffer.getvalue())


def _write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_bytes(path, stream.getvalue().encode('utf-8-sig'))


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _configuration(config):
    out = copy.deepcopy(DEFAULTS)
    for key in out:
        if key in config:
            if isinstance(out[key], dict):
                unknown = set(config[key]) - set(out[key])
                if unknown:
                    raise ValueError(f'{key}に未知の設定があります: {sorted(unknown)}')
                out[key].update(config[key])
            else:
                out[key] = copy.deepcopy(config[key])
    if not out['models'] or len(set(out['models'])) != len(out['models']) or set(out['models']) - {'ridge', 'xgboost', 'mlp', 'residual_flat', 'residual_block'}:
        raise ValueError('比較モデルの一覧が不正です。')
    if out['ablation_family'] not in ('ridge', 'xgboost', 'mlp', 'residual_flat', 'residual_block'):
        raise ValueError('群除去用のモデル族が不正です。')
    if not out['seeds'] or len(set(out['seeds'])) != len(out['seeds']) or any(type(s) is not int or s < 0 for s in out['seeds']):
        raise ValueError('seedには重複のない非負整数を指定してください。')
    if out['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('deviceはauto、cpu、cudaのいずれかです。')
    for key in ('max_epochs', 'patience', 'batch_size', 'depth', 'width', 'group_width', 'predict_batch_size', 'checkpoint_every'):
        if type(out['nn'][key]) is not int or out['nn'][key] < 1:
            raise ValueError(f'nn.{key}には正整数が必要です。')
    for key in ('learning_rate', 'gradient_clip'):
        if not np.isfinite(out['nn'][key]) or out['nn'][key] <= 0:
            raise ValueError(f'nn.{key}には正の有限値が必要です。')
    for key in ('weight_decay', 'min_delta', 'eta_min'):
        if not np.isfinite(out['nn'][key]) or out['nn'][key] < 0:
            raise ValueError(f'nn.{key}には非負の有限値が必要です。')
    if not 0 <= out['nn']['dropout'] < 1:
        raise ValueError('dropoutは0以上1未満です。')
    if not out['ridge']['alphas'] or any(not np.isfinite(a) or a <= 0 for a in out['ridge']['alphas']):
        raise ValueError('Ridgeのalphaには正の有限値が必要です。')
    for key in ('max_rounds', 'max_depth', 'early_stopping_rounds', 'nthread'):
        if type(out['xgboost'][key]) is not int or out['xgboost'][key] < 1:
            raise ValueError(f'xgboost.{key}には正整数が必要です。')
    for key in ('learning_rate', 'subsample', 'colsample_bytree'):
        if not np.isfinite(out['xgboost'][key]) or not 0 < out['xgboost'][key] <= 1:
            raise ValueError(f'xgboost.{key}は0より大きく1以下です。')
    for key in ('min_child_weight', 'reg_alpha', 'reg_lambda'):
        if not np.isfinite(out['xgboost'][key]) or out['xgboost'][key] < 0:
            raise ValueError(f'xgboost.{key}には非負の有限値が必要です。')
    if out['nn']['eta_min'] > out['nn']['learning_rate']:
        raise ValueError('eta_minは初期learning_rate以下にしてください。')
    return out


def _runtime(config):
    versions = {'python': platform.python_version(), 'numpy': np.__version__}
    needed = ['scikit-learn'] if 'ridge' in config['models'] else []
    if 'xgboost' in config['models']:
        needed.append('xgboost')
    neural = any(m in config['models'] for m in ('mlp', 'residual_flat', 'residual_block'))
    if neural or config['device'] in ('auto', 'cuda'):
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            versions['torch'] = torch.__version__
        except ImportError:
            cuda = False
            if neural or config['device'] == 'cuda':
                raise
    else:
        cuda = False
    if config['device'] == 'cuda' and not cuda:
        raise RuntimeError('CUDAを指定しましたが、利用できるGPUがありません。')
    device = 'cuda' if cuda and config['device'] != 'cpu' else 'cpu'
    for package in needed:
        versions[package] = importlib.metadata.version(package)
    return {'versions': versions, 'device': device}


def _identity(ctx, config):
    root = Path(__file__).resolve().parent
    sources = {name: _file_hash(root / name) for name in ('train.py', 'models.py')}
    return {'training_protocol': 'trace3d_next_single_target_paper_v2', 'input': ctx['manifest'],
            'target_names': list(ctx['target_names']), 'target_units': list(ctx['target_units']),
            'configuration': config, 'runtime': _runtime(config), 'sources': sources,
            'selection': 'minimum_ensemble_validation_mean_normalized_squared_error',
            'scalar_reflection': 'mean_of_original_and_affine_mirror_prediction',
            'ridge_seeds': 'deterministic_first_seed_only',
            'nn_training_objective': 'MSE_of_symmetrized_prediction',
            'ridge_xgb_training_objective': 'MSE_on_original_plus_mirrored_training_rows',
            'xgb_early_stopping': 'MAE_of_symmetrized_validation_prediction',
            'primary_metrics': 'mean_and_sample_SD_of_per_seed_metrics; not_ensemble_metrics',
            'paper_profile': 'independent_single_target; gated_block64; residual_width512_depth6',
            'test_used_for_selection': False}


def _checked_context(ctx):
    x = np.asarray(ctx['X'])
    y = np.asarray(ctx['Y'])
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not x.shape[1] or not y.shape[1]:
        raise ValueError('学習用X/Yの形状が不正です。')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('学習用X/Yに非有限値があります。')
    p = x.shape[1]
    signs = np.asarray(ctx['mirror_signs'], dtype=np.float64)
    offset = np.asarray(ctx['mirror_offset'], dtype=np.float64)
    if signs.shape != (p,) or offset.shape != (p,) or not np.isin(signs, [-1., 1.]).all() or not np.isfinite(offset).all():
        raise ValueError('鏡映変換の定義が不正です。')
    if not np.allclose((signs + 1.) * offset, 0., atol=1e-12, rtol=0.):
        raise ValueError('鏡映変換が二回で元に戻りません。')
    indices = [int(i) for values in ctx['groups'].values() for i in values]
    if sorted(indices) != list(range(p)):
        raise ValueError('情報群と入力列の対応が一致しません。')
    split = ctx['splits']
    rows = [int(i) for key in ('train', 'valid', 'test') for i in split[key]]
    if sorted(rows) != list(range(len(x))) or any(not len(split[k]) for k in ('train', 'valid', 'test')):
        raise ValueError('訓練・検証・テストの分割が不正です。')
    return x.shape


def _mirror(x, signs, offset):
    # 標準化後の鏡映は平行移動を含む。float32で二回変換すると木の境界を跨ぐため、
    # 各モデルが入力をfloat32化する直前までfloat64で両方の向きを作る。
    return np.asarray(x, dtype=np.float64) * np.asarray(signs, dtype=np.float64) + np.asarray(offset, dtype=np.float64)


def _subgroups(ctx, indices):
    local = {int(original): i for i, original in enumerate(indices)}
    return {name: [local[int(i)] for i in values if int(i) in local]
            for name, values in ctx['groups'].items() if any(int(i) in local for i in values)}


def _nmse(y, prediction):
    if np.asarray(y).shape != np.asarray(prediction).shape:
        raise ValueError('目的値と予測値の形状が一致しません。')
    value = float(np.mean(np.square(np.asarray(prediction, np.float64) - np.asarray(y, np.float64))))
    if not np.isfinite(value):
        raise ValueError('正規化MSEが有限値ではありません。')
    return value


def _metrics(ctx, y, prediction):
    y, prediction = np.asarray(y, np.float64), np.asarray(prediction, np.float64)
    if y.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError('予測値の形状または有限性に問題があります。')
    rows = []
    for j, name in enumerate(ctx['target_names']):
        difference = prediction[:, j] - y[:, j]
        denominator = float(np.square(y[:, j] - y[:, j].mean()).sum())
        rows.append({'target': name, 'unit': ctx['target_units'][j], 'n': len(y),
            'mae': float(np.abs(difference).mean()),
            'rmse': float(np.sqrt(np.square(difference).mean())),
            'r2': float(1. - np.square(difference).sum() / denominator) if denominator > 0 else None})
    return rows


def _original_units(ctx, y):
    return np.asarray(y, dtype=np.float64) * np.asarray(ctx['y_scale']) + np.asarray(ctx['y_mean'])


def _task_identity(experiment_hash, family, seed, indices, config):
    return {'experiment_hash': experiment_hash, 'family': family, 'seed': int(seed),
            'column_indices': list(map(int, indices)), 'configuration': config}


def _cleanup_completed_checkpoint(directory, identity):
    """完了結果を確定したNNだけ、再開専用の大きい一時保存を除く。"""
    if identity['family'] in ('mlp', 'residual_flat', 'residual_block'):
        checkpoint = Path(directory) / 'last_epoch.pt'
        try:
            checkpoint.unlink(missing_ok=True)
        except OSError as exc:
            # 完了モデルの利用は妨げず、保存先の削除権限の問題だけを通知する。
            print(f'完了モデルは保存済みですが、一時チェックポイントを削除できません: {checkpoint}: {exc}', flush=True)


def _read_complete(directory, identity):
    path = directory / 'completed.json'
    if not path.exists():
        return None
    result = _load_json(path)
    if result.get('identity') != identity or result.get('identity_sha256') != _digest(identity) or result.get('status') != 'passed':
        raise ValueError('保存済みモデルの設定が一致しません。別の実行先を使用してください。')
    for name, expected in result['artifact_sha256'].items():
        p = directory / name
        if not p.is_file() or _file_hash(p) != expected:
            raise ValueError('保存済みモデルまたは検証予測が欠落・破損しています: ' + str(p))
    _cleanup_completed_checkpoint(directory, identity)
    return result


def _complete(directory, identity, model_name, metadata, valid_prediction):
    if not np.isfinite(valid_prediction).all():
        raise ValueError('検証予測に非有限値があります。')
    _write_npz(directory / 'valid_prediction.npz', prediction=np.asarray(valid_prediction, np.float64))
    result = {'status': 'passed', 'identity': identity, 'identity_sha256': _digest(identity),
              'model_file': model_name, 'metadata': metadata,
              'artifact_sha256': {name: _file_hash(directory / name)
                                 for name in (model_name, 'valid_prediction.npz')}}
    _write_json(directory / 'completed.json', result)
    # 最終重みと検証予測のハッシュを記録し、completed.jsonを原子的に確定した後だけ削除。
    _cleanup_completed_checkpoint(directory, identity)
    return result


def _fit_ridge(ctx, directory, identity):
    from sklearn.linear_model import Ridge
    columns = np.asarray(identity['column_indices'], dtype=int)
    tr, va = (np.asarray(ctx['splits'][name], dtype=int) for name in ('train', 'valid'))
    x = np.asarray(ctx['X'][tr][:, columns], np.float64)
    xv = np.asarray(ctx['X'][va][:, columns], np.float64)
    s, b = np.asarray(ctx['mirror_signs'])[columns], np.asarray(ctx['mirror_offset'])[columns]
    xa = np.concatenate([x, _mirror(x, s, b)]).astype(np.float64)
    ya = np.concatenate([ctx['Y'][tr], ctx['Y'][tr]]).astype(np.float64)
    candidates = []
    best = None
    for alpha in identity['configuration']['ridge']['alphas']:
        model = Ridge(alpha=float(alpha), solver='cholesky', fit_intercept=True)
        model.fit(xa, ya)
        prediction = (np.asarray(model.predict(xv)).reshape(len(xv), -1)
                      + np.asarray(model.predict(_mirror(xv, s, b))).reshape(len(xv), -1)) * 0.5
        score = _nmse(ctx['Y'][va], prediction)
        candidates.append({'alpha': float(alpha), 'valid_nmse': score})
        if best is None or score < best[0]:
            best = (score, float(alpha), model, prediction)
    score, alpha, model, prediction = best
    _write_npz(directory / 'model.npz', coefficient=np.asarray(model.coef_, np.float64).reshape(ctx['Y'].shape[1], len(columns)),
               intercept=np.asarray(model.intercept_, np.float64).reshape(-1))
    metadata = {'selected_alpha': alpha, 'alpha_candidates': candidates, 'valid_nmse': score,
                'n_parameters': int(model.coef_.size + model.intercept_.size),
                'deterministic_estimator': True}
    return _complete(directory, identity, 'model.npz', metadata, prediction)


def _fit_xgboost(ctx, directory, identity, runtime):
    import xgboost as xgb
    columns = np.asarray(identity['column_indices'], dtype=int)
    tr, va = (np.asarray(ctx['splits'][name], dtype=int) for name in ('train', 'valid'))
    x = np.asarray(ctx['X'][tr][:, columns], np.float64)
    xv = np.asarray(ctx['X'][va][:, columns], np.float64)
    s, b = np.asarray(ctx['mirror_signs'])[columns], np.asarray(ctx['mirror_offset'])[columns]
    xva = np.concatenate([xv, _mirror(xv, s, b)])
    dtrain = xgb.DMatrix(np.concatenate([x, _mirror(x, s, b)]),
                        label=np.concatenate([ctx['Y'][tr], ctx['Y'][tr]]))
    dvalid = xgb.DMatrix(xva, label=np.concatenate([ctx['Y'][va], ctx['Y'][va]]))
    cfg = identity['configuration']['xgboost']
    params = {'objective': 'reg:squarederror', 'tree_method': 'hist',
              'device': runtime['device'], 'multi_strategy': 'one_output_per_tree',
              'num_target': int(ctx['Y'].shape[1]), 'disable_default_eval_metric': 1,
              'eta': cfg['learning_rate'], 'max_depth': cfg['max_depth'],
              'subsample': cfg['subsample'], 'colsample_bytree': cfg['colsample_bytree'],
              'min_child_weight': cfg['min_child_weight'], 'reg_alpha': cfg['reg_alpha'],
              'reg_lambda': cfg['reg_lambda'], 'seed': identity['seed'], 'nthread': cfg['nthread']}
    nvalid, ntarget = len(va), ctx['Y'].shape[1]

    def invariant_metric(prediction, _):
        values = np.asarray(prediction).reshape(2 * nvalid, ntarget)
        symmetric = 0.5 * (values[:nvalid] + values[nvalid:])
        return 'sym_mae', float(np.mean(np.abs(np.asarray(ctx['Y'][va], np.float64) - symmetric)))

    history = {}
    # 木モデルは完了単位で再開する。途中停止した当該モデルは同じseedで再学習する。
    model = xgb.train(params, dtrain, num_boost_round=cfg['max_rounds'], evals=[(dvalid, 'valid')],
                      custom_metric=invariant_metric, maximize=False,
                      early_stopping_rounds=cfg['early_stopping_rounds'],
                      evals_result=history, verbose_eval=100)
    best_round = int(model.best_iteration) + 1
    values = model.predict(dvalid, iteration_range=(0, best_round)).reshape(2 * nvalid, ntarget)
    prediction = 0.5 * (values[:nvalid] + values[nvalid:])
    temporary = directory / 'model.partial.ubj'
    model.save_model(temporary)
    temporary.replace(directory / 'model.ubj')
    _write_json(directory / 'history.json', history)
    metadata = {'best_round': best_round, 'rounds_run': len(history['valid']['sym_mae']),
                'valid_nmse': _nmse(ctx['Y'][va], prediction), 'n_parameters': None,
                'number_of_target_trees_at_best': int(best_round * ntarget),
                'resume_policy': 'completed_model; interrupted_model_retrains_same_seed'}
    return _complete(directory, identity, 'model.ubj', metadata, prediction)


def _torch_setup(seed, device):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.manual_seed(int(seed))
    if device == 'cuda':
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch


def _new_network(ctx, family, columns, cfg, device):
    from .models import DescriptorMLP
    return DescriptorMLP(len(columns), ctx['Y'].shape[1], family, _subgroups(ctx, columns),
        width=cfg['width'], depth=cfg['depth'], dropout=cfg['dropout'], group_width=cfg['group_width']).to(device)


def _save_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    torch.save(value, temporary)
    temporary.replace(path)


def _torch_prediction(model, x, signs, offset, batch_size, device):
    import torch
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            values = np.asarray(x[start:start + batch_size], np.float64)
            mirrored = _mirror(values, signs, offset)
            xb = torch.as_tensor(values.astype(np.float32), device=device)
            xm = torch.as_tensor(mirrored.astype(np.float32), device=device)
            pieces.append((0.5 * (model(xb) + model(xm))).cpu().numpy())
    if not pieces:
        raise ValueError('予測する行がありません。')
    result = np.concatenate(pieces)
    if not np.isfinite(result).all():
        raise ValueError('ニューラルネットワークの予測が有限値ではありません。')
    return result


def _fit_neural(ctx, directory, identity, runtime):
    columns = np.asarray(identity['column_indices'], dtype=int)
    family, seed, cfg = identity['family'], identity['seed'], identity['configuration']['nn']
    device = runtime['device']
    torch = _torch_setup(seed, device)
    from .models import parameter_count
    model = _new_network(ctx, family, columns, cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'],
                                weight_decay=cfg['weight_decay'], foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['max_epochs'], eta_min=cfg['eta_min'])
    tr, va = (np.asarray(ctx['splits'][name], dtype=int) for name in ('train', 'valid'))
    x = np.asarray(ctx['X'][tr][:, columns], np.float64)
    y = np.asarray(ctx['Y'][tr], np.float32)
    xv = np.asarray(ctx['X'][va][:, columns], np.float64)
    signs, offset = np.asarray(ctx['mirror_signs'])[columns], np.asarray(ctx['mirror_offset'])[columns]
    tx = torch.as_tensor(x.astype(np.float32), device=device)
    tm = torch.as_tensor(_mirror(x, signs, offset).astype(np.float32), device=device)
    ty = torch.as_tensor(y, device=device)
    checkpoint = directory / 'last_epoch.pt'
    start_epoch, best_score, best_epoch, bad_epochs, best_state, history = 0, float('inf'), -1, 0, None, []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved.get('identity') != identity or saved.get('identity_sha256') != _digest(identity):
            raise ValueError('途中保存NNの定義が一致しません。')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        scheduler.load_state_dict(saved['scheduler_state'])
        start_epoch = int(saved['next_epoch'])
        best_score, best_epoch = float(saved['best_score']), int(saved['best_epoch'])
        bad_epochs, best_state, history = int(saved['bad_epochs']), saved['best_state'], saved['history']
        print(f'{family} seed={seed}: epoch {start_epoch}から再開します。', flush=True)
    for epoch in range(start_epoch, cfg['max_epochs']):
        if bad_epochs >= cfg['patience']:
            break
        # epochごとの乱数を固定し、最後の保存epochから再開しても同じ順序にする。
        epoch_seed = (int(seed) + 1000003 * (epoch + 1)) % (2 ** 31 - 1)
        torch.manual_seed(epoch_seed)
        if device == 'cuda':
            torch.cuda.manual_seed_all(epoch_seed)
        permutation = np.random.default_rng(epoch_seed).permutation(len(tr))
        model.train()
        train_sum = 0.0
        for start in range(0, len(tr), cfg['batch_size']):
            batch = torch.as_tensor(permutation[start:start + cfg['batch_size']], device=device)
            xb, yb = tx[batch], ty[batch]
            optimizer.zero_grad(set_to_none=True)
            prediction = 0.5 * (model(xb) + model(tm[batch]))
            loss = torch.mean(torch.square(prediction - yb))
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'{family} seed={seed} epoch={epoch + 1}: 学習損失が非有限値です。')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            optimizer.step()
            train_sum += float(loss.detach().cpu()) * len(batch)
        validation = _torch_prediction(model, xv, signs, offset, cfg['predict_batch_size'], device)
        score = _nmse(ctx['Y'][va], validation)
        scheduler.step()
        improved = score < best_score - cfg['min_delta']
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            bad_epochs += 1
        row = {'epoch': epoch + 1, 'train_nmse': train_sum / len(tr), 'valid_nmse': score,
               'best_epoch': best_epoch + 1, 'bad_epochs': bad_epochs,
               'learning_rate': float(optimizer.param_groups[0]['lr'])}
        history.append(row)
        save_now = ((epoch + 1) % cfg['checkpoint_every'] == 0
                    or epoch + 1 == cfg['max_epochs'] or bad_epochs >= cfg['patience'])
        if save_now:
            _save_torch(checkpoint, {'identity': identity, 'identity_sha256': _digest(identity),
                'next_epoch': epoch + 1, 'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(),
                'best_score': best_score,
                'best_epoch': best_epoch, 'bad_epochs': bad_epochs, 'best_state': best_state, 'history': history})
            _write_json(directory / 'history.json', history)
        if epoch == 0 or (epoch + 1) % 10 == 0 or bad_epochs >= cfg['patience']:
            print(f'{family} seed={seed} epoch={epoch + 1}: valid NMSE={score:.6g} / best={best_score:.6g}', flush=True)
    if best_state is None:
        raise RuntimeError('有効なNNの学習結果がありません。')
    model.load_state_dict(best_state)
    prediction = _torch_prediction(model, xv, signs, offset, cfg['predict_batch_size'], device)
    _save_torch(directory / 'model.pt', {'identity_sha256': _digest(identity), 'state_dict': best_state})
    metadata = {'best_epoch': best_epoch + 1, 'epochs_run': len(history),
                'valid_nmse': _nmse(ctx['Y'][va], prediction), 'n_parameters': parameter_count(model),
                'resume_policy': 'last_saved_epoch; deterministic_epoch_seed_and_shuffle',
                'checkpoint_every': cfg['checkpoint_every'],
                'checkpoint_retention': 'periodic_and_final_until_completed; then_remove_optimizer_checkpoint',
                'optimizer': 'Adam', 'scheduler': 'CosineAnnealingLR',
                'group_gates': ({name: float(value) for name, value in zip(model.group_names,
                    torch.sigmoid(model.group_gate_logits).detach().cpu())} if family == 'residual_block' else {})}
    return _complete(directory, identity, 'model.pt', metadata, prediction)


def _fit_one(ctx, directory, experiment_hash, family, seed, columns, config, runtime):
    directory.mkdir(parents=True, exist_ok=True)
    identity = _task_identity(experiment_hash, family, seed, columns, config)
    completed = _read_complete(directory, identity)
    if completed is not None:
        print(f'保存済みモデルを再利用: {family} seed={seed}', flush=True)
        return completed
    _write_json(directory / 'status.json', {'status': 'running', 'identity_sha256': _digest(identity)})
    started = time.monotonic()
    try:
        if family == 'ridge':
            completed = _fit_ridge(ctx, directory, identity)
        elif family == 'xgboost':
            completed = _fit_xgboost(ctx, directory, identity, runtime)
        else:
            completed = _fit_neural(ctx, directory, identity, runtime)
        _write_json(directory / 'status.json', {'status': 'passed', 'identity_sha256': _digest(identity),
                                               'elapsed_seconds': time.monotonic() - started})
        return completed
    except Exception as exc:
        _write_json(directory / 'status.json', {'status': 'failed', 'identity_sha256': _digest(identity),
                                               'reason': type(exc).__name__ + ': ' + str(exc)})
        raise


def _loaded_predictor(ctx, directory, completed, runtime):
    family = completed['identity']['family']
    columns = np.asarray(completed['identity']['column_indices'], dtype=int)
    signs, offset = np.asarray(ctx['mirror_signs'])[columns], np.asarray(ctx['mirror_offset'])[columns]
    path = directory / completed['model_file']
    if family == 'ridge':
        with np.load(path, allow_pickle=False) as data:
            coefficient, intercept = data['coefficient'], data['intercept']
        def inner(x):
            a = np.asarray(x[:, columns], np.float64)
            mirrored = _mirror(a, signs, offset).astype(np.float64)
            return 0.5 * ((a @ coefficient.T + intercept) + (mirrored @ coefficient.T + intercept))
    elif family == 'xgboost':
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(path)
        booster.set_param({'device': runtime['device']})
        end = completed['metadata']['best_round']
        def inner(x):
            a = np.asarray(x[:, columns], np.float64)
            values = np.concatenate([a, _mirror(a, signs, offset)])
            result = booster.predict(xgb.DMatrix(values), iteration_range=(0, end)).reshape(len(values), ctx['Y'].shape[1])
            return 0.5 * (result[:len(a)] + result[len(a):])
    else:
        import torch
        cfg = completed['identity']['configuration']['nn']
        model = _new_network(ctx, family, columns, cfg, runtime['device'])
        saved = torch.load(path, map_location=runtime['device'], weights_only=True)
        if saved['identity_sha256'] != completed['identity_sha256']:
            raise ValueError('NN重みの識別情報が一致しません。')
        model.load_state_dict(saved['state_dict'])
        def inner(x):
            return _torch_prediction(model, np.asarray(x[:, columns], np.float64), signs, offset,
                                     cfg['predict_batch_size'], runtime['device'])
    def predict(x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != ctx['X'].shape[1] or not len(x) or not np.isfinite(x).all():
            raise ValueError('予測入力には有限の標準化済み全列が必要です。')
        result = np.asarray(inner(x), np.float64)
        if result.shape != (len(x), ctx['Y'].shape[1]) or not np.isfinite(result).all():
            raise ValueError('モデル予測が不正です。')
        return result
    return predict


def _lock(path, identity):
    if path.exists():
        if _load_json(path) != identity:
            raise ValueError('この保存先には異なる学習設定があります。別の保存先を使ってください。')
    else:
        _write_json(path, identity)


def _load_valid(directory):
    with np.load(directory / 'valid_prediction.npz', allow_pickle=False) as data:
        return np.asarray(data['prediction'], np.float64)


def _seed_metric_summary(seed_metrics):
    """seedごとの指標を平均と標本標準偏差(ddof=1)に集約する。"""
    rows = []
    for j, metric in enumerate(seed_metrics[0]):
        row = {'target': metric['target'], 'unit': metric['unit'], 'n_seeds': len(seed_metrics)}
        for key in ('mae', 'rmse', 'r2'):
            values = [m[j][key] for m in seed_metrics]
            if any(v is None for v in values):
                row[key + '_mean'], row[key + '_sd'] = None, None
            else:
                row[key + '_mean'] = float(np.mean(values))
                row[key + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)
    return rows


def _paired_deltas(full_entry, ablated_entry):
    if full_entry['seeds'] != ablated_entry['seeds']:
        raise ValueError('群除去と全特徴のseedの対応が一致しません。')
    by_seed, summaries = [], []
    for seed, full_metrics, ablated_metrics in zip(full_entry['seeds'], full_entry['seed_test_metrics'],
                                                 ablated_entry['seed_test_metrics']):
        items = []
        for full, ablated in zip(full_metrics, ablated_metrics):
            if full['target'] != ablated['target']:
                raise ValueError('群除去と全特徴の物性の対応が一致しません。')
            row = {'seed': seed, 'target': full['target'], 'unit': full['unit']}
            for key in ('mae', 'rmse', 'r2'):
                row['delta_' + key] = (float(ablated[key] - full[key])
                    if ablated[key] is not None and full[key] is not None else None)
            items.append(row)
        by_seed.append(items)
    for j, item in enumerate(by_seed[0]):
        row = {'target': item['target'], 'unit': item['unit'], 'n_seeds': len(by_seed)}
        for key in ('delta_mae', 'delta_rmse', 'delta_r2'):
            values = [items[j][key] for items in by_seed]
            row[key + '_mean'] = float(np.mean(values)) if all(v is not None for v in values) else None
            row[key + '_sd'] = (float(np.std(values, ddof=1))
                if len(values) > 1 and all(v is not None for v in values) else None)
        summaries.append(row)
    return by_seed, summaries


def _family_metrics(ctx, predictions, valid_predictions, family, seeds):
    tr, va, te = (np.asarray(ctx['splits'][name], dtype=int) for name in ('train', 'valid', 'test'))
    averaged = np.mean(predictions, axis=0)
    averaged_valid = np.mean(valid_predictions, axis=0)
    raw = _original_units(ctx, averaged)
    raw_valid = _original_units(ctx, averaged_valid)
    y = np.asarray(ctx['y'])
    seed_metrics = [_metrics(ctx, y[te], _original_units(ctx, p)) for p in predictions]
    seed_valid_metrics = [_metrics(ctx, y[va], _original_units(ctx, p)) for p in valid_predictions]
    row = {'family': family, 'seeds': list(seeds), 'n_seeds': len(seeds),
           'valid_nmse': _nmse(ctx['Y'][va], averaged_valid),
           'test_nmse': _nmse(ctx['Y'][te], averaged),
           'valid_metrics': _metrics(ctx, y[va], raw_valid),
           'test_metrics': _metrics(ctx, y[te], raw), 'seed_test_metrics': seed_metrics,
           'seed_valid_metrics': seed_valid_metrics,
           'seed_metric_summary': {'valid': _seed_metric_summary(seed_valid_metrics),
                                   'test': _seed_metric_summary(seed_metrics)},
           'primary_metric_definition': 'mean_and_sample_SD_of_per_seed_metrics',
           'ensemble': 'arithmetic_mean_of_original_unit_seed_predictions'}
    return row, raw_valid, raw


def run_training(ctx, run_dir, config):
    """全特徴で比較し、検証集合だけで選択後にテストを評価する。"""
    _checked_context(ctx)
    if ctx['Y'].shape[1] != 1:
        raise ValueError('論文プロトコルでは物性ごとに単一出力モデルを学習します。物性を一つに分けて実行してください。')
    cfg = _configuration(config)
    identity = _identity(ctx, cfg)
    experiment_hash = _digest(identity)
    base = Path(run_dir) / 'training'
    base.mkdir(parents=True, exist_ok=True)
    _lock(base / 'identity.json', identity)
    _write_json(base / 'summary.json', {'status': 'running', 'experiment_hash': experiment_hash})
    tasks = {}
    try:
        columns = list(range(ctx['X'].shape[1]))
        for family in cfg['models']:
            seeds = cfg['seeds'][:1] if family == 'ridge' else cfg['seeds']
            tasks[family] = []
            for seed in seeds:
                directory = base / family / ('seed_' + str(seed))
                completed = _fit_one(ctx, directory, experiment_hash, family, seed, columns, cfg, identity['runtime'])
                tasks[family].append((directory, completed))
        # この段階まで、テスト目的値で選択・早期停止をしていない。
        va = np.asarray(ctx['splits']['valid'], dtype=int)
        scores = {family: _nmse(ctx['Y'][va], np.mean([_load_valid(d) for d, _ in rows], axis=0))
                  for family, rows in tasks.items()}
        selected = min(cfg['models'], key=lambda family: (scores[family], cfg['models'].index(family)))
        selection = {'experiment_hash': experiment_hash, 'selected_family': selected,
                     'valid_nmse_by_family': scores, 'rule': identity['selection'],
                     'test_used_for_selection': False}
        _lock(base / 'selection.json', selection)
        te = np.asarray(ctx['splits']['test'], dtype=int)
        models, metric_rows = [], []
        for family, rows in tasks.items():
            seeds = [c['identity']['seed'] for _, c in rows]
            predictions = [_loaded_predictor(ctx, d, c, identity['runtime'])(ctx['X'][te]) for d, c in rows]
            validation = [_load_valid(d) for d, _ in rows]
            entry, raw_valid, raw_test = _family_metrics(ctx, predictions, validation, family, seeds)
            entry['parameter_counts'] = [c['metadata'].get('n_parameters') for _, c in rows]
            entry['model_metadata'] = [c['metadata'] for _, c in rows]
            entry['predictions_file'] = family + '/predictions.npz'
            _write_npz(base / entry['predictions_file'],
                valid_gdb_ids=np.asarray(ctx['gdb_ids'])[va], test_gdb_ids=np.asarray(ctx['gdb_ids'])[te],
                valid_prediction=raw_valid, test_prediction=raw_test,
                valid_target=np.asarray(ctx['y'])[va], test_target=np.asarray(ctx['y'])[te],
                seed_test_predictions=np.asarray([_original_units(ctx, p) for p in predictions]),
                target_names=np.asarray(ctx['target_names'], dtype='U'), target_units=np.asarray(ctx['target_units'], dtype='U'))
            models.append(entry)
            for split_name in ('valid', 'test'):
                metric_rows.extend({'family': family, 'split': split_name, **v}
                                   for v in entry['seed_metric_summary'][split_name])
        summary = {'status': 'passed', 'experiment_hash': experiment_hash, 'input_manifest': ctx['manifest'],
                   'selected_family': selected, 'test_used_for_selection': False,
                   'configuration': cfg, 'runtime': identity['runtime'], 'models': models,
                   'n_features': ctx['X'].shape[1], 'n_targets': ctx['Y'].shape[1],
                   'limitation': '同一の固定分割でのモデル比較。文献ベンチマークや他記述子比較の完了を意味しない。'}
        _write_csv(base / 'metrics.csv', metric_rows)
        _write_json(base / 'summary.json', summary)
        return summary
    except Exception as exc:
        _write_json(base / 'summary.json', {'status': 'failed', 'experiment_hash': experiment_hash,
                                          'reason': type(exc).__name__ + ': ' + str(exc)})
        raise


def _training_state(ctx, run_dir, config):
    cfg = _configuration(config)
    identity = _identity(ctx, cfg)
    base = Path(run_dir) / 'training'
    summary = _load_json(base / 'summary.json')
    selection = _load_json(base / 'selection.json')
    if summary.get('status') != 'passed' or summary.get('experiment_hash') != _digest(identity) or selection.get('experiment_hash') != _digest(identity):
        raise ValueError('現在の定義に対応するモデル比較が正常終了していません。')
    if selection['selected_family'] != summary['selected_family']:
        raise ValueError('モデル選択の記録が不一致です。')
    return cfg, identity, base, summary


def load_selected_predictor(ctx, run_dir, config):
    """戻り値は(predict_fn, metadata)。predict_fnの入力は標準化済み全列。"""
    cfg, identity, base, summary = _training_state(ctx, run_dir, config)
    family = summary['selected_family']
    seeds = cfg['seeds'][:1] if family == 'ridge' else cfg['seeds']
    models = []
    for seed in seeds:
        directory = base / family / ('seed_' + str(seed))
        tid = _task_identity(_digest(identity), family, seed, list(range(ctx['X'].shape[1])), cfg)
        completed = _read_complete(directory, tid)
        if completed is None:
            raise ValueError('選択済みモデルがありません。')
        models.append(_loaded_predictor(ctx, directory, completed, identity['runtime']))
    def predict(x):
        return _original_units(ctx, np.mean([model(x) for model in models], axis=0))
    return predict, {'family': family, 'seeds': seeds, 'experiment_hash': _digest(identity),
                     'input': 'standardized_full_columns', 'output': 'original_target_units',
                     'reflection_invariant_by_prediction_averaging': True}


def run_ablation(ctx, run_dir, config):
    """事前指定したモデル族を固定し、各群の列を除いて最初から再学習する。"""
    _checked_context(ctx)
    cfg, identity, training_base, full_summary = _training_state(ctx, run_dir, config)
    family = cfg['ablation_family']
    if family not in cfg['models']:
        raise ValueError('群除去に指定したモデル族の全特徴モデルがありません。')
    full_entry = next(row for row in full_summary['models'] if row['family'] == family)
    seeds = cfg['seeds'][:1] if family == 'ridge' else cfg['seeds']
    base = Path(run_dir) / 'ablation'
    base.mkdir(parents=True, exist_ok=True)
    # Ridgeのalphaは全特徴で決めた値を維持し、群ごとに探索を増やさない。
    ablation_cfg = copy.deepcopy(cfg)
    if family == 'ridge':
        ablation_cfg['ridge']['alphas'] = [full_entry['model_metadata'][0]['selected_alpha']]
    aid = {'training_experiment_hash': _digest(identity), 'family': family,
           'groups': list(ctx['groups']), 'configuration': ablation_cfg,
           'definition': 'remove_group_columns_and_retrain; frozen_scaler; no_new_column_selection'}
    _lock(base / 'identity.json', aid)
    _write_json(base / 'summary.json', {'status': 'running', 'identity_sha256': _digest(aid)})
    rows, csv_rows = [], []
    try:
        te, va = (np.asarray(ctx['splits'][name], dtype=int) for name in ('test', 'valid'))
        full_by_target = {m['target']: m for m in full_entry['test_metrics']}
        for group, removed in ctx['groups'].items():
            remove = set(map(int, removed))
            columns = [i for i in range(ctx['X'].shape[1]) if i not in remove]
            if not columns:
                raise ValueError('群除去後の入力列が空です。')
            models = []
            for seed in seeds:
                directory = base / ('drop_' + group) / ('seed_' + str(seed))
                completed = _fit_one(ctx, directory, _digest(aid), family, seed, columns, ablation_cfg, identity['runtime'])
                models.append((directory, completed))
            prediction = [_loaded_predictor(ctx, d, c, identity['runtime'])(ctx['X'][te]) for d, c in models]
            validation = [_load_valid(d) for d, _ in models]
            entry, raw_valid, raw_test = _family_metrics(ctx, prediction, validation, family, seeds)
            entry.update(removed_group=group, n_features=len(columns),
                         n_removed=len(remove), parameter_counts=[c['metadata'].get('n_parameters') for _, c in models])
            entry['paired_seed_deltas'], entry['paired_delta_summary'] = _paired_deltas(full_entry, entry)
            entry['delta_definition'] = 'ablated_minus_full_paired_by_same_seed'
            for metric in entry['paired_delta_summary']:
                csv_rows.append({'removed_group': group, 'family': family, **metric})
            for metric in entry['test_metrics']:
                metric['delta_mae_from_full'] = metric['mae'] - full_by_target[metric['target']]['mae']
                metric['delta_rmse_from_full'] = metric['rmse'] - full_by_target[metric['target']]['rmse']
            _write_npz(base / ('drop_' + group) / 'predictions.npz',
                valid_gdb_ids=np.asarray(ctx['gdb_ids'])[va], test_gdb_ids=np.asarray(ctx['gdb_ids'])[te],
                valid_prediction=raw_valid, test_prediction=raw_test,
                valid_target=np.asarray(ctx['y'])[va], test_target=np.asarray(ctx['y'])[te],
                seed_test_predictions=np.asarray([_original_units(ctx, p) for p in prediction]),
                target_names=np.asarray(ctx['target_names'], dtype='U'),
                target_units=np.asarray(ctx['target_units'], dtype='U'))
            rows.append(entry)
            _write_json(base / 'progress.json', {'status': 'running', 'completed_groups': [r['removed_group'] for r in rows]})
        result = {'status': 'passed', 'identity_sha256': _digest(aid), 'family': family,
                  'full_model_metrics': full_entry, 'ablations': rows,
                  'interpretation': '群を除いた再学習の差。特徴間相関があるため個別群の因果寄与や独立性を証明しない。',
                  'no_refit_of_descriptor_basis_columns_or_scaler': True}
        _write_csv(base / 'metrics.csv', csv_rows)
        _write_json(base / 'summary.json', result)
        return result
    except Exception as exc:
        _write_json(base / 'summary.json', {'status': 'failed', 'identity_sha256': _digest(aid),
                                          'reason': type(exc).__name__ + ': ' + str(exc)})
        raise
