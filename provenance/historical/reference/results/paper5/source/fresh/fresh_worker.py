"""Independent Paper5 worker. The frozen package owns all fitting and scientific checks."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import time

CHECKPOINT_INTERVAL = 100
STRESS_BATCH = 25
TARGET_FOLDERS = {'prediction': 'training', 'ablation': 'ablation'}
STAGES = ('preflight', 'prediction', 'ablation', 'stress', 'report')


@contextmanager
def _override(module, name, replacement):
    """Temporarily replace one storage boundary in this dedicated, single-stage process."""
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def _json(path):
    return json.loads(path.read_bytes())


def _members(root, paths):
    return {path.relative_to(root).as_posix(): path for path in sorted(paths)}


def _required_restore(store, key, dest):
    record = store.restore(key, dest)
    if not record or not record['terminal']:
        raise ValueError(f'現在の独立実行で完了保存を確認できません。{key}')
    return record


def _checkpoint_details(train, directory, identity):
    """Read only checkpoints from this isolated run. Never use an unverified foreign epoch."""
    import torch
    value = torch.load(directory / 'last_epoch.pt', map_location='cpu', weights_only=True)
    if value['identity'] != identity or value['identity_sha256'] != train._digest(identity):
        raise ValueError('途中保存の実験条件が一致しません。')
    epoch = value['next_epoch']
    history = value['history']
    if (type(epoch) is not int or not 1 <= epoch <= identity['configuration']['nn']['max_epochs']
            or len(history) != epoch or history[-1]['epoch'] != epoch):
        raise ValueError('途中保存のepochと履歴が一致しません。')
    return epoch, history


def _fit_files(directory, completed):
    names = {'completed.json', 'status.json', *completed['artifact_sha256']}
    if (directory / 'history.json').is_file():
        names.add('history.json')
    return {name: directory / name for name in sorted(names)}


@contextmanager
def training_hooks(train, science_dir, store):
    """One fitting process, one local task at a time. The frozen per-epoch optimizer is untouched."""
    science_dir = Path(science_dir)
    old_fit = train._fit_one
    old_save = train._save_torch
    old_write = train._write_json
    old_complete = train._complete
    active = {}

    def publish_checkpoint(epoch):
        directory = active['directory']
        paths = {name: directory / name for name in ('last_epoch.pt', 'history.json')}
        started = time.monotonic()
        store.publish(active['key'], epoch, paths)
        active['confirmed_epoch'] = epoch
        print(f'途中保存確定 {active["key"]} epoch {epoch} ({time.monotonic() - started:.1f} 秒)', flush=True)

    def save_torch(path, value):
        path = Path(path)
        if not active or path != active['directory'] / 'last_epoch.pt':
            return old_save(path, value)
        epoch = value['next_epoch']
        nn = value['identity']['configuration']['nn']
        final = epoch >= nn['max_epochs'] or value['bad_epochs'] >= nn['patience']
        save = active['confirmed_epoch'] == 0 or epoch % CHECKPOINT_INTERVAL == 0 or final
        active['history_epoch'] = epoch if save else 0
        if save:
            old_save(path, value)

    def write_json(path, value):
        if active and path == active['directory'] / 'history.json' and 'history_epoch' in active:
            epoch = active.pop('history_epoch')
            if epoch:
                old_write(path, value)
                publish_checkpoint(epoch)
            return
        return old_write(path, value)

    def complete(directory, identity, model_name, metadata, valid_prediction):
        if model_name == 'model.pt':
            metadata = dict(metadata, checkpoint_every=CHECKPOINT_INTERVAL,
                            checkpoint_retention='first_candidate_then_each_100_epochs_and_final; completed_fit_supersedes_checkpoint')
        return old_complete(directory, identity, model_name, metadata, valid_prediction)

    def fit_one(ctx, directory, experiment_hash, family, seed, columns, config, runtime):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        identity = train._task_identity(experiment_hash, family, seed, columns, config)
        key = 'fits/' + directory.relative_to(science_dir).as_posix()
        latest = store.latest(key)
        try:
            if latest and latest['terminal']:
                _required_restore(store, key, directory)
                completed = train._read_complete(directory, identity)
                if completed is None:
                    raise ValueError(f'確定済みモデルの完了記録がありません。{key}')
                print(f'この独立実行の完了モデルを再利用 {key}', flush=True)
                return completed

            # An interrupted publication can leave a fully valid fit or checkpoint locally.
            # Compare the local epoch with the confirmed one before restoring either copy.
            complete_path = directory / 'completed.json'
            active.update(key=key, directory=directory, confirmed_epoch=0)
            if not complete_path.exists():
                checkpoint = directory / 'last_epoch.pt'
                local_epoch, history = 0, []
                if checkpoint.is_file():
                    try:
                        local_epoch, history = _checkpoint_details(train, directory, identity)
                    except Exception:
                        if not latest:
                            raise
                remote_epoch = int(latest['step']) if latest else 0
                if latest and remote_epoch >= local_epoch:
                    record = store.restore(key, directory)
                    if not record or record['terminal'] or record['step'] != remote_epoch:
                        raise ValueError(f'途中保存の世代が変わりました。{key}')
                    loaded_epoch, _ = _checkpoint_details(train, directory, identity)
                    if loaded_epoch != remote_epoch:
                        raise ValueError(f'途中保存のepochを照合できません。{key}')
                    active['confirmed_epoch'] = remote_epoch
                elif local_epoch:
                    old_write(directory / 'history.json', history)
                    publish_checkpoint(local_epoch)
            completed = old_fit(ctx, directory, experiment_hash, family, seed, columns, config, runtime)
            # Re-open model + valid predictions using the frozen checks before signaling success.
            confirmed = train._read_complete(directory, identity)
            if confirmed is None or confirmed != completed:
                raise ValueError(f'完了モデルと検証予測を照合できません。{key}')
            status = directory / 'status.json'
            if not status.is_file() or _json(status).get('status') != 'passed':
                old_write(status, {'status': 'passed', 'identity_sha256': completed['identity_sha256'],
                                   'recovered_from_verified_local_completion': True})
            step = max(1, int(completed['metadata'].get('epochs_run', completed['metadata'].get('rounds_run', 1))))
            store.publish(key, step, _fit_files(directory, completed), terminal=True)
            print(f'モデル・検証予測の保存確定 {key}', flush=True)
            return completed
        finally:
            active.clear()

    def target_wrapper(fn, stage):
        part = TARGET_FOLDERS[stage]

        def run_target(ctx, run_dir, config):
            target = ctx['target_names'][0]
            base = Path(run_dir) / part
            key = f'targets/{target}/{part}'
            if store.latest(key):
                _required_restore(store, key, base)
                result = _json(base / 'summary.json')
                expected_training = train._digest(train._identity(ctx, train._configuration(config)))
                saved_training = (result.get('experiment_hash') if stage == 'prediction'
                                  else _json(base / 'identity.json').get('training_experiment_hash'))
                if result['status'] != 'passed' or expected_training != saved_training:
                    raise ValueError(f'確定済みの物性結果を照合できません。{key}')
                print(f'この独立実行の物性別集計を再利用 {key}', flush=True)
                return result
            result = fn(ctx, run_dir, config)
            if result['status'] != 'passed':
                raise ValueError(f'物性別集計を照合できません。{key}')
            # Per-fit weights already have their own durable bundles.
            # Include the lightweight histories and all paper tables/predictions in this bundle
            # so report generation on a fresh runtime never downloads all model weights.
            paths = [p for p in base.rglob('*') if p.is_file() and
                     (p.suffix in ('.json', '.csv') or p.name in ('predictions.npz', 'valid_prediction.npz'))]
            store.publish(key, 1, _members(base, paths), terminal=True)
            return result
        return run_target

    with ExitStack() as stack:
        for name, fn in [('_fit_one', fit_one), ('_save_torch', save_torch), ('_write_json', write_json),
                         ('_complete', complete), ('run_training', target_wrapper(train.run_training, 'prediction')),
                         ('run_ablation', target_wrapper(train.run_ablation, 'ablation'))]:
            stack.enter_context(_override(train, name, fn))
        yield


@contextmanager
def stress_hooks(stress, science_dir, store):
    """Confirm small batches of the frozen scientific cache, including each cohort's final batch."""
    old_load, old_save = stress._load_feature_record, stress._save_feature_record
    groups = {}

    def visit(folder, gid):
        if folder not in groups:
            ids = _json(folder.parent / 'cohort_selection.json')['cohorts'][folder.name]
            groups[folder] = {value: (i, ids) for i, value in enumerate(ids)}
        index, ids = groups[folder][gid]
        start = index // STRESS_BATCH * STRESS_BATCH
        stop = min(start + STRESS_BATCH, len(ids))
        if index + 1 != stop:
            return
        key = f'stress_cache/{folder.parent.name}/{folder.name}/{start:04d}'
        if store.latest(key):
            return
        members = [folder / f'gdb_{i:06d}.{ext}' for i in ids[start:stop] for ext in ('json', 'npz')]
        store.publish(key, stop, _members(science_dir, members), terminal=True)
        print(f'stress 途中保存確定 {folder.name} {stop}/{len(ids)}', flush=True)

    def load(folder, gid, *args):
        result = old_load(folder, gid, *args)
        if result is not None:
            visit(folder, gid)
        return result

    def save(folder, gid, values, meta):
        result = old_save(folder, gid, values, meta)
        visit(folder, gid)
        return result

    with _override(stress, '_load_feature_record', load), _override(stress, '_save_feature_record', save):
        yield


def _stage_files(science_dir, stage):
    files = [science_dir / 'stages' / f'{stage}.json']
    if stage == 'preflight':
        files.extend(science_dir / name for name in ('run_identity.json', 'input_receipt.json',
                     'paper_config.json', 'fresh_run_policy.json', 'runtime_smoke.json'))
        if (science_dir / 'fresh_session.json').is_file():
            files.append(science_dir / 'fresh_session.json')
        files.extend(p for p in (science_dir / 'source').rglob('*') if p.is_file())
        files.extend(p for p in (science_dir / 'stress').rglob('*.json')
                     if p.name in ('cohort_selection.json', 'identity.json', 'stress_preflight.json'))
    if stage == 'stress':
        files.extend(p for p in (science_dir / 'stress').rglob('*') if p.is_file() and
                     'feature_cache' not in p.relative_to(science_dir).parts and p.suffix in ('.csv', '.json'))
    if stage == 'report':
        files.extend(p for p in (science_dir / 'report').rglob('*') if p.is_file())
        files.extend(science_dir / name for name in ('return_inventory.json', 'TRACE3D_Paper5_Return.zip'))
    return _members(science_dir, files)


def _restore_targets(science_dir, store, config, stage):
    part = TARGET_FOLDERS[stage]
    for target in config['targets']:
        key = f'targets/{target}/{part}'
        _required_restore(store, key, science_dir / key)


def execute(stage, input_dir, job_root, config, store):
    """Use one independently identified job and one local scientific output tree across all stages."""
    if stage not in STAGES:
        raise ValueError(f'未知の段階 {stage}')
    if not isinstance(config, dict):
        config = _json(Path(config))
    job_root = Path(job_root).resolve()
    input_dir = Path(input_dir).resolve()
    if (job_root == Path('/content/drive') or Path('/content/drive') in job_root.parents or
            job_root == input_dir or job_root.is_relative_to(input_dir) or input_dir.is_relative_to(job_root / 'results')):
        raise ValueError('独立計算の作業先にはDriveや固定入力とは別のローカルフォルダを指定してください。')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['MPLBACKEND'] = 'Agg'
    from trace3d_next import core, run, train
    identity = core.run_identity(config)
    science_dir = job_root / 'results' / core.digest(identity)[:20]
    science_dir.mkdir(parents=True, exist_ok=True)
    preflight_key = 'stages/preflight'
    preflight = store.latest(preflight_key)
    if preflight:
        _required_restore(store, preflight_key, science_dir)
        saved_identity = _json(science_dir / 'run_identity.json')
        if saved_identity != identity:
            changes = {k: [v, identity['software'].get(k)] for k, v in saved_identity['software'].items()
                       if v != identity['software'].get(k)}
            raise ValueError('この実行IDの計算環境・入力定義・設定・科学計算コードと一致しません。'
                             f' 環境の差（保存時、現在） {changes}')
    elif stage != 'preflight' or any(k.startswith(('fits/', 'targets/', 'stages/', 'stress_cache/')) for k in store.keys()):
        raise ValueError('この実行IDでpreflightの保存確定が必要です。')
    driver_hashes = {}
    driver_dir = Path(__file__).resolve().parent
    for name in ('fresh_worker.py', 'fresh_store.py', 'fresh_cloud.py', 'fresh_session.py', 'fresh_runner.py', 'fresh_input.py'):
        source = driver_dir / name
        if source.is_file():
            driver_hashes[name] = core.sha_file(source)
            if not preflight:
                dest = science_dir / 'source' / 'fresh' / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(source.read_bytes())
    if preflight:
        if _json(science_dir / 'fresh_run_policy.json')['fresh_driver_sha256'] != driver_hashes:
            raise ValueError('現在の実行IDを開始した独立実行コードと一致しません。')
    else:
        core.write_json(science_dir / 'fresh_run_policy.json', {
            'scientific_run_sha256': core.digest(identity),
            'fresh_driver_sha256': driver_hashes,
            'frozen_checkpoint_candidate_period_epochs': config['nn']['checkpoint_every'],
            'neural_checkpoint_interval_epochs': CHECKPOINT_INTERVAL,
            'extra_checkpoints': ['first save opportunity for a new fit', 'early stopping or last epoch'],
            'completed_fits': 'model, validation predictions and completion metadata',
            'stress_cache_batch_molecules': STRESS_BATCH,
        })
    key = 'stages/' + stage
    if store.latest(key):
        _required_restore(store, key, science_dir)
        if stage == 'report':
            dest = store.publish_return(science_dir / 'TRACE3D_Paper5_Return.zip')
            print(f'返送用ZIPの保存確定 {dest}', flush=True)
        print(f'独立実行の確定済み段階 {stage}', flush=True)
        return science_dir

    if stage == 'stress':
        _required_restore(store, 'stages/ablation', science_dir)
    if stage in ('ablation', 'report'):
        _required_restore(store, 'stages/prediction', science_dir)
        _restore_targets(science_dir, store, config, 'prediction')
    if stage == 'report':
        _required_restore(store, 'stages/ablation', science_dir)
        _restore_targets(science_dir, store, config, 'ablation')
        if config.get('stress', {}).get('enabled', True):
            _required_restore(store, 'stages/stress', science_dir)
    with ExitStack() as stack:
        if stage in TARGET_FOLDERS:
            stack.enter_context(training_hooks(train, science_dir, store))
        elif stage == 'stress':
            from trace3d_next import stress
            for cache_key in sorted(k for k in store.keys() if k.startswith('stress_cache/')):
                _required_restore(store, cache_key, science_dir)
            stack.enter_context(stress_hooks(stress, science_dir, store))
        result = run.execute(stage, input_dir, job_root / 'results', job_root / 'work', config)
    if result != science_dir or _json(science_dir / 'stages' / f'{stage}.json')['status'] != 'passed':
        raise ValueError(f'計算結果の完了状態を照合できません。{stage}')
    if stage == 'report' and config.get('stress', {}).get('enabled', True):
        if not _json(science_dir / 'report' / 'summary.json')['all_reported_stages_passed']:
            raise ValueError('未完了の段階を含むため最終レポートを確定できません。')
    store.publish(key, 1, _stage_files(science_dir, stage), terminal=True)
    if stage == 'report':
        dest = store.publish_return(science_dir / 'TRACE3D_Paper5_Return.zip')
        print(f'返送用ZIPの保存確定 {dest}', flush=True)
    print(f'独立実行の段階保存確定 {stage}', flush=True)
    return science_dir
