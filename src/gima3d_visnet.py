"""確定QM9構造を用いる、論文参照用の独立ViSNet学習。

PyG公式ViSNetの層・パラメータ・出力は変更しない。固定構造について
半径グラフだけを前計算し、距離計算に渡す。元のGIMA実装は変更しない。
"""
from __future__ import annotations
import copy
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from torch import nn
import torch_geometric
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import ViSNet
from torch_geometric.nn.models import visnet as pyg_visnet

VERSION = 'GIMA3D_VisNet_reference_v1.0.0'
TARGETS = ['mu', 'alpha', 'gap', 'U0', 'Cv']
FAMILY = 'ViSNet'
DEFAULT_CONFIG = {
    'version': VERSION, 'targets': TARGETS, 'seed': 42,
    'batch_size': 32, 'max_epochs': 700, 'patience': 60, 'min_delta': 1e-4,
    'learning_rate': 5e-4, 'weight_decay': 1e-6, 'gradient_clip': 5.0,
    'eta_min': 1e-7, 'checkpoint_every': 1,
    'selection_metric': 'standardized_validation_MAE',
    'model': {'lmax': 2, 'vecnorm_type': 'max_min', 'trainable_vecnorm': True,
              'num_heads': 8, 'num_layers': 6, 'hidden_channels': 128,
              'num_rbf': 32, 'trainable_rbf': True, 'max_z': 100,
              'cutoff': 5.0, 'max_num_neighbors': 32, 'vertex': True,
              'reduce_op': 'sum', 'derivative': False},
    'neighbor_backend': 'precomputed_native_torch_radius_strict_lt_with_self_loops',
    'model_input': 'atomic_numbers_and_saved_QM9_DFT_coordinates',
    'model_reflection_policy': 'invariant_scalar_readout; no_GIMA_feature_mirror_averaging',
}
ATOMIC_NUMBERS = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial.' + uuid.uuid4().hex)
    try:
        with temporary.open('wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False).encode())


def write_torch(path, value):
    buffer = io.BytesIO(); torch.save(value, buffer); atomic_bytes(path, buffer.getvalue())


def require(condition, text):
    if not condition:
        raise ValueError(text)


def _configuration(cfg, synthetic=False):
    cfg = copy.deepcopy(DEFAULT_CONFIG if cfg is None else cfg)
    require(set(cfg) == set(DEFAULT_CONFIG), 'ViSNet設定の項目が一致しません。')
    require(cfg['targets'] == TARGETS and cfg['seed'] == 42, '参照計算は5物性・seed 42で固定します。')
    require(cfg['selection_metric'] == 'standardized_validation_MAE', 'モデル選択の定義が異なります。')
    require(cfg['checkpoint_every'] == 1, '参照計算は各epochで再開情報を保存します。')
    require(cfg['model']['cutoff'] == 5.0 and cfg['model']['max_num_neighbors'] == 32,
            '固定半径グラフのcutoff・近傍数とモデル設定が不一致です。')
    if not synthetic:
        require(cfg == DEFAULT_CONFIG, '論文参照用のViSNet設定が変更されています。')
    require(torch_geometric.__version__ == '2.8.1', 'torch-geometric 2.8.1が必要です。')
    return cfg


def runtime_identity():
    return {'torch': str(torch.__version__), 'torch_geometric': torch_geometric.__version__,
            'numpy': np.__version__, 'cuda_runtime': torch.version.cuda,
            'cuda_available': torch.cuda.is_available(),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'official_visnet_source_sha256': sha_file(inspect.getfile(pyg_visnet)),
            'adapter_source_sha256': sha_file(__file__)}


def radius_edges(pos, cutoff=5.0, max_num_neighbors=32):
    """小さい固定分子の全原子対を調べる。原子数制限で近傍切捨てを排除。"""
    require(pos.device.type == 'cpu' and pos.dtype == torch.float32,
            '前計算の座標はCPU float32で指定してください。')
    n = len(pos)
    require(0 < n <= max_num_neighbors, '近傍の切捨てが起こり得る原子数です。')
    require(pos.shape == (n, 3) and torch.isfinite(pos).all().item(), '座標の形状・有限性が不正です。')
    difference = pos[:, None, :] - pos[None, :, :]
    distance = torch.linalg.vector_norm(difference, dim=-1)
    off_diagonal = ~torch.eye(n, dtype=torch.bool)
    require(torch.all(distance[off_diagonal] > 1e-7).item(), '原子間距離がゼロまたは極端に小さい構造です。')
    # radius_graphのsource_to_target順。各targetについてsourceを並べる。
    target, source = torch.where(distance.T < float(cutoff))
    return torch.stack((source, target), dim=0).contiguous()


class FixedGeometryDistance(nn.Module):
    """公式Distanceと同じ距離・向きで、固定済み半径グラフを受け取る。"""
    def __init__(self, cutoff, max_num_neighbors):
        super().__init__(); self.cutoff = cutoff; self.max_num_neighbors = max_num_neighbors
        self.add_self_loops = True; self.edge_index = None

    def forward(self, pos, batch):
        require(self.edge_index is not None, '半径グラフが設定されていません。')
        edge_index = self.edge_index
        edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
        mask = edge_index[0] != edge_index[1]
        edge_weight = torch.zeros(edge_vec.size(0), dtype=pos.dtype, device=pos.device)
        edge_weight[mask] = torch.norm(edge_vec[mask], dim=-1)
        return edge_index, edge_weight, edge_vec


class ViSNetWrapper(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = ViSNet(**cfg['model'])
        self.model.representation_model.distance = FixedGeometryDistance(
            cfg['model']['cutoff'], cfg['model']['max_num_neighbors'])

    def forward(self, data):
        self.model.representation_model.distance.edge_index = data.edge_index
        result, derivative = self.model(data.z, data.pos, data.batch)
        return result.reshape(-1, 1)


def graph_context_from_arrays(gdb_ids, elements, coordinates, input_audit=None):
    """原子・座標の検査とグラフ化。検査用の小分子にも共通の処理を使う。"""
    ids = [int(v) for v in gdb_ids]
    require(len(ids) == len(set(ids)) == len(elements) == len(coordinates), '構造のID・件数が不一致です。')
    graphs, hashes, atom_counts, edge_counts = [], [], [], []
    for gid, symbols, coords in zip(ids, elements, coordinates):
        xyz = np.asarray(coords, dtype=np.float64)
        require(0 < len(symbols) <= 29 and xyz.shape == (len(symbols), 3) and np.isfinite(xyz).all(), 'QM9座標の形状が不正です。')
        require(all(symbol in ATOMIC_NUMBERS for symbol in symbols), 'QM9にない元素があります。')
        geometry = {'gdb_id': gid, 'elements': list(symbols), 'xyz': xyz.tolist()}
        hashes.append(digest(geometry)); atom_counts.append(len(symbols))
        pos = torch.tensor(xyz, dtype=torch.float32)
        edges = radius_edges(pos); edge_counts.append(edges.shape[1])
        graphs.append(Data(z=torch.tensor([ATOMIC_NUMBERS[e] for e in symbols], dtype=torch.long),
                           pos=pos, edge_index=edges, gdb_id=torch.tensor([gid], dtype=torch.long)))
    manifest = {'version': VERSION, 'source': 'saved_QM9_DFT_coordinates', 'gdb_ids': ids,
        'geometry_sha256_by_id': hashes, 'n_atoms_by_id': atom_counts, 'n_edges_by_id': edge_counts,
        'input_checkpoint_audit': input_audit,
        'original_coordinate_dtype': 'float64', 'model_coordinate_dtype': 'float32',
        'edge_policy': DEFAULT_CONFIG['neighbor_backend'], 'cutoff_A': 5.0,
        'max_num_neighbors': 32, 'maximum_atoms_allowed': 29,
        'self_loops': True, 'neighbor_truncation': False, 'rdkit_geometry_generation': False}
    manifest['sha256'] = digest(manifest)
    return {'graphs': graphs, 'geometry_manifest': manifest}


def load_graph_context(ctx):
    from gima3d_next.stress import read_saved_inputs
    expected = {'protocol_hash': ctx['summary']['protocol_hash'],
                'dataset_hash': ctx['summary']['dataset_hash'], 'mode': 'paper',
                'execution_ids': list(ctx['gdb_ids'])}
    saved, audit = read_saved_inputs(ctx['input_dir'], ctx['gdb_ids'], expected,
                                     input_kind=ctx.get('input_kind', 'native'))
    elements, coordinates = [], []
    for gid in ctx['gdb_ids']:
        molecule = saved[gid]['molecule']; body = dict(molecule)
        h = body.pop('serialization_sha256', None)
        require(digest(body) == h and body['gdb_id'] == gid, '保存QM9構造のID・ハッシュが不一致です。')
        elements.append(body['elements']); coordinates.append(body['xyz'])
    result = graph_context_from_arrays(ctx['gdb_ids'], elements, coordinates, audit)
    result['geometry_manifest']['serialized_molecule_sha256_by_id'] = [saved[g]['molecule']['serialization_sha256'] for g in ctx['gdb_ids']]
    result['geometry_manifest'].pop('sha256')
    result['geometry_manifest']['sha256'] = digest(result['geometry_manifest'])
    return result


def _check_graph_context(ctx, graph_context):
    graphs = graph_context['graphs']; manifest = graph_context['geometry_manifest']
    body = dict(manifest); saved = body.pop('sha256', None)
    require(digest(body) == saved and manifest['gdb_ids'] == list(ctx['gdb_ids']), '構造manifestのID・ハッシュが不一致です。')
    require(len(graphs) == len(ctx['gdb_ids']), '構造の件数が不一致です。')
    require([int(g.gdb_id.item()) for g in graphs] == list(ctx['gdb_ids']), '構造の行順が不一致です。')
    split = ctx['splits']
    rows = [int(i) for name in ('train', 'valid', 'test') for i in split[name]]
    require(sorted(rows) == list(range(len(graphs))) and all(len(split[k]) for k in ('train', 'valid', 'test')), '分割の行番号が不正です。')
    require(ctx['target_names'] == TARGETS and np.asarray(ctx['y']).shape == (len(graphs), 5), '目的変数の形状が不正です。')
    require(np.isfinite(ctx['y']).all() and np.isfinite(ctx['Y']).all(), '目的変数に非有限値があります。')
    if not ctx['manifest'].get('synthetic', False):
        require(len(graphs) == 10000 and [len(split[k]) for k in ('train', 'valid', 'test')] == [8000, 1000, 1000], '固定10000分子の分割が不一致です。')


def _seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _identity(ctx, graph_context, target, cfg):
    from gima3d_next.run import target_context
    sub = target_context(ctx, target)
    return {'version': VERSION, 'target': target, 'seed': 42, 'configuration': cfg,
            'input_manifest': sub['manifest'], 'geometry_manifest_sha256': graph_context['geometry_manifest']['sha256'],
            'runtime': runtime_identity(), 'test_used_for_selection': False,
            'parameter_selection': 'validation_only_early_stopping; no_test_tuning',
            'model_input': cfg['model_input'], 'model_reflection_policy': cfg['model_reflection_policy']}


def _make_loaders(ctx, graph_context, target, cfg):
    j = ctx['target_names'].index(target)
    dataset = [Data(z=g.z, pos=g.pos, edge_index=g.edge_index, gdb_id=g.gdb_id,
                    y_norm=torch.tensor([ctx['Y'][i, j]], dtype=torch.float32))
               for i, g in enumerate(graph_context['graphs'])]
    generators = {name: torch.Generator().manual_seed(cfg['seed'] + i)
                  for i, name in enumerate(('train', 'valid', 'test'))}
    loaders = {name: DataLoader([dataset[int(i)] for i in ctx['splits'][name]],
                 batch_size=cfg['batch_size'], shuffle=(name == 'train'), num_workers=0,
                 pin_memory=torch.cuda.is_available(), generator=generators[name])
               for name in generators}
    return loaders, generators


@torch.no_grad()
def _predict(model, loader, device):
    model.eval(); predictions, ids = [], []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        require(torch.isfinite(output).all().item(), 'ViSNet予測に非有限値があります。')
        predictions.append(output.detach().cpu().numpy().astype(np.float64))
        ids.extend(batch.gdb_id.detach().cpu().tolist())
    return np.concatenate(predictions, axis=0), ids


def _rng_state(generators):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'loader': {k: v.get_state() for k, v in generators.items()}}


def _restore_rng(state, generators):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        require(torch.cuda.is_available(), 'GPUの再開情報をCPUでは使用できません。')
        torch.cuda.set_rng_state_all(state['cuda'])
    for k, v in generators.items():
        v.set_state(state['loader'][k])


def _save_resume(folder, state):
    # 新世代を保存してからポインタを確定。途中停止でも前世代を保持する。
    name = f"checkpoints/epoch_{state['epoch']:04d}.pt"
    path = folder / name; write_torch(path, state)
    pointer = {'version': VERSION, 'epoch': state['epoch'], 'identity_sha256': state['identity_sha256'],
               'file': name, 'sha256': sha_file(path)}
    write_json(folder / 'resume.json', pointer)
    for old in (folder / 'checkpoints').glob('epoch_*.pt'):
        if old != path:
            old.unlink(missing_ok=True)


def _load_resume(folder, identity_hash):
    pointer = folder / 'resume.json'
    if not pointer.exists():
        return None
    value = read_json(pointer); relative = Path(value['file'])
    require(not relative.is_absolute() and '..' not in relative.parts, '再開情報の相対パスが不正です。')
    path = folder / relative
    require(value['identity_sha256'] == identity_hash and path.is_file() and sha_file(path) == value['sha256'], '再開情報の条件・ハッシュが一致しません。')
    state = torch.load(path, map_location='cpu', weights_only=False)
    require(state['identity_sha256'] == identity_hash and state['epoch'] == value['epoch'], '再開epochの識別情報が不一致です。')
    return state


def preflight(ctx, graph_context, cfg, out):
    cfg = _configuration(cfg, ctx['manifest'].get('synthetic', False)); _check_graph_context(ctx, graph_context)
    _seed(cfg['seed']); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ViSNetWrapper(cfg).to(device)
    # 本計算と同じbatch_sizeで、訓練集合中の原子数が大きい構造を使用する。
    chosen = sorted((int(i) for i in ctx['splits']['train']),
                    key=lambda i: (-len(graph_context['graphs'][i].z), i))[:cfg['batch_size']]
    sample = [graph_context['graphs'][i] for i in chosen]
    batch = Batch.from_data_list(sample).to(device)
    model.train(); prediction = model(batch); loss = prediction.square().mean(); loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    require(torch.isfinite(prediction).all().item() and gradients and all(torch.isfinite(g).all().item() for g in gradients), 'ViSNetの順伝播・勾配に非有限値があります。')
    model.eval()
    with torch.no_grad():
        original = model(batch).detach()
        transformed = batch.clone()
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], device=device)
        transformed.pos = batch.pos @ rotation.T + torch.tensor([1.2, -0.8, .5], device=device)
        rotated = model(transformed).detach()
        transformed.pos = batch.pos * torch.tensor([-1., 1., 1.], device=device)
        reflected = model(transformed).detach()
    require(torch.allclose(original, rotated, atol=2e-4, rtol=2e-4) and torch.allclose(original, reflected, atol=2e-4, rtol=2e-4), 'ViSNetの回転・並進・鏡映スカラー不変性が確認できません。')
    result = {'status': 'passed', 'version': VERSION, 'n_molecules_checked': len(sample),
        'n_parameters': sum(p.numel() for p in model.parameters()), 'runtime': runtime_identity(),
        'geometry_manifest_sha256': graph_context['geometry_manifest']['sha256'],
        'rotation_translation_max_abs_difference': float((original-rotated).abs().max()),
        'reflection_max_abs_difference': float((original-reflected).abs().max()),
        'finite_forward_backward': True, 'full_model_training_performed': False}
    write_json(Path(out) / 'visnet_preflight.json', result)
    print('ViSNetの入力・順伝播・勾配・対称性確認が完了しました。', flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def validate_saved_target(target_dir, expected_receipt=None, expected_cfg=None):
    """集計時にも使える、学習済み保存物の読取専用検査。"""
    target_dir = Path(target_dir); base = target_dir / 'training'
    completed_path = base / 'ViSNet/seed_42/completed.json'
    require(completed_path.is_file(), 'ViSNet物性が未完了です: ' + target_dir.name)
    completed = read_json(completed_path); identity = read_json(base / 'identity.json')
    require(completed.get('status') == 'passed' and completed.get('identity_sha256') == digest(identity), 'ViSNet完了記録の識別情報が不一致です。')
    require(identity.get('target') == target_dir.name and identity.get('seed') == 42, 'ViSNet物性・seedが不一致です。')
    if expected_cfg is not None:
        require(identity['configuration'] == expected_cfg, 'ViSNet設定が一致しません。')
    if expected_receipt is not None:
        from gima3d_parallel import _target_receipt
        require(identity['input_manifest'] == _target_receipt(expected_receipt, target_dir.name), 'ViSNetとGIMAの入力定義が一致しません。')
    require(set(completed.get('artifact_sha256', {})) == {'summary.json', 'ViSNet/predictions.npz', 'ViSNet/seed_42/model.pt', 'ViSNet/seed_42/history.json'}, 'ViSNet完了成果物の一覧が不一致です。')
    for name, sha in completed['artifact_sha256'].items():
        path = base / name
        require(path.is_file() and sha_file(path) == sha, 'ViSNet保存結果が欠落または破損しています: ' + str(path))
    summary = read_json(base / 'summary.json')
    require(summary.get('status') == 'passed' and summary['experiment_hash'] == digest(identity) and
            summary['input_manifest'] == identity['input_manifest'] and summary['configuration'] == identity['configuration'] and
            summary['test_used_for_selection'] is False and summary['selected_family'] == FAMILY,
            'ViSNet要約の条件・完了状態が不一致です。')
    require(summary.get('n_features') is None and summary.get('n_targets') == 1, 'ViSNet入力・出力の定義が不一致です。')
    models = summary.get('models', [])
    require(len(models) == 1 and models[0]['family'] == FAMILY and models[0]['seeds'] == [42] and models[0]['n_seeds'] == 1, 'ViSNet参照計算のseedが不一致です。')
    with np.load(base / 'ViSNet/predictions.npz', allow_pickle=False) as data:
        require(data['target_names'].tolist() == [target_dir.name] and data['target_units'].tolist() == identity['input_manifest']['target_units'], 'ViSNet保存予測の物性・単位が不一致です。')
        observed = {}
        for split in ('valid', 'test'):
            ids = data[split + '_gdb_ids']; n = len(ids)
            require(ids.ndim == 1 and len(np.unique(ids)) == n and n > 0, 'ViSNet予測IDが不正です。')
            for suffix in ('prediction', 'target'):
                array = data[split + '_' + suffix]
                require(array.shape == (n, 1) and np.isfinite(array).all(), 'ViSNet保存予測の形状・有限性が不正です。')
            observed[split] = ids.tolist()
        require(not set(observed['valid']) & set(observed['test']), 'ViSNetの検証・テスト分子が重複しています。')
        require(data['seed_test_predictions'].shape == (1, len(observed['test']), 1) and
                np.array_equal(data['seed_test_predictions'][0], data['test_prediction']), 'ViSNetのseed予測が一致しません。')
        if not identity['input_manifest'].get('synthetic', False):
            from gima3d_fixed.dataset_policy import make_dataset_spec
            expected = make_dataset_spec()['splits_by_gdb_id']
            require(all(observed[k] == expected[k] for k in ('valid', 'test')), 'ViSNetの分割IDが確定版と異なります。')
    return summary


def validate_complete(ctx, graph_context, target, out, cfg):
    directory = Path(out) / 'targets' / target
    completed = directory / 'training/ViSNet/seed_42/completed.json'
    if not completed.exists():
        return None
    identity = _identity(ctx, graph_context, target, cfg)
    require(read_json(directory / 'training/identity.json') == identity, 'ViSNetの再利用条件・実行環境が前回と異なります。')
    return validate_saved_target(directory, ctx['manifest'], cfg)


def run_target(ctx, graph_context, target, out, cfg=None, stop_after_epoch=None):
    """一物性を独立学習する。stop_after_epochは小規模再開検査だけに使用。"""
    from gima3d_next.run import target_context
    from gima3d_next.train import _family_metrics, _write_npz, _write_csv
    cfg = _configuration(cfg, ctx['manifest'].get('synthetic', False)); _check_graph_context(ctx, graph_context)
    require(target in TARGETS, '対象外の物性です。')
    if stop_after_epoch is not None:
        require(ctx['manifest'].get('synthetic', False), '強制中断は合成入力の検査専用です。')
    cached = validate_complete(ctx, graph_context, target, out, cfg)
    if cached is not None:
        print('ViSNet 完了済み結果を再利用:', target, flush=True); return cached
    base = Path(out) / 'targets' / target / 'training'; folder = base / 'ViSNet/seed_42'
    folder.mkdir(parents=True, exist_ok=True)
    identity = _identity(ctx, graph_context, target, cfg); experiment_hash = digest(identity)
    if (base / 'identity.json').exists():
        require(read_json(base / 'identity.json') == identity, 'ViSNetの再開条件・実行環境が異なります。')
    else:
        write_json(base / 'identity.json', identity)
    write_json(base / 'summary.json', {'status': 'running', 'experiment_hash': experiment_hash})
    _seed(cfg['seed']); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ViSNetWrapper(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['max_epochs'], eta_min=cfg['eta_min'])
    loaders, generators = _make_loaders(ctx, graph_context, target, cfg)
    sub = target_context(ctx, target); valid_rows = np.asarray(ctx['splits']['valid'], dtype=int)
    best, best_epoch, stale, history, best_state, elapsed = float('inf'), 0, 0, [], None, 0.0
    first_epoch = 1
    checkpoint = _load_resume(folder, experiment_hash)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        best, best_epoch, stale = checkpoint['best'], checkpoint['best_epoch'], checkpoint['stale']
        history, best_state, elapsed = checkpoint['history'], checkpoint['best_model'], checkpoint['elapsed_seconds']
        first_epoch = checkpoint['epoch'] + 1; _restore_rng(checkpoint['rng'], generators)
        print(f'ViSNet {target}: epoch {first_epoch}から再開', flush=True)
    started = time.perf_counter()
    try:
        for epoch in range(first_epoch, cfg['max_epochs'] + 1):
            if stale >= cfg['patience']:
                break
            model.train(); loss_sum = 0.0; n = 0; epoch_started = time.perf_counter()
            for batch in loaders['train']:
                batch = batch.to(device); optimizer.zero_grad(set_to_none=True)
                prediction = model(batch); loss = nn.functional.mse_loss(prediction, batch.y_norm.reshape(-1, 1))
                require(torch.isfinite(loss).item(), 'ViSNet学習損失が非有限です。')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
                require(torch.isfinite(norm).item(), 'ViSNet勾配が非有限です。')
                optimizer.step(); loss_sum += float(loss.detach()) * batch.num_graphs; n += batch.num_graphs
            scheduler.step()
            normalized_valid, ids = _predict(model, loaders['valid'], device)
            require(ids == np.asarray(ctx['gdb_ids'])[valid_rows].tolist(), '検証予測の行順が異なります。')
            # 正解は元のfloat64を使う。float32に丸めた巨大なU0等を評価しない。
            raw_valid = normalized_valid * sub['y_scale'] + sub['y_mean']
            valid_mae = float(np.mean(np.abs(raw_valid - np.asarray(sub['y'])[valid_rows])))
            standardized = valid_mae / float(sub['y_scale'][0])
            require(np.isfinite(standardized), '検証MAEが非有限です。')
            history.append({'epoch': epoch, 'train_mse': loss_sum / n, 'valid_mae': valid_mae,
                            'standardized_valid_mae': standardized,
                            'epoch_compute_seconds': time.perf_counter() - epoch_started})
            if standardized < best - cfg['min_delta']:
                best, best_epoch, stale = standardized, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            state = {'version': VERSION, 'identity_sha256': experiment_hash, 'epoch': epoch,
                'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'best': best, 'best_epoch': best_epoch, 'stale': stale, 'best_model': best_state,
                'history': history, 'elapsed_seconds': elapsed + time.perf_counter() - started,
                'rng': _rng_state(generators)}
            _save_resume(folder, state)
            print(f'ViSNet {target}: epoch {epoch}/{cfg["max_epochs"]}, valid MAE={valid_mae:.6g}, '
                  f'best={best_epoch}, stale={stale}/{cfg["patience"]}, epoch秒={time.perf_counter()-epoch_started:.1f}', flush=True)
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                write_json(base / 'summary.json', {'status': 'paused_for_test', 'experiment_hash': experiment_hash})
                return {'status': 'paused_for_test', 'epoch': epoch}
        require(best_state is not None, '有限なViSNet最良モデルがありません。')
        model.load_state_dict(best_state); model.to(device)
        valid_pred, valid_ids = _predict(model, loaders['valid'], device)
        test_pred, test_ids = _predict(model, loaders['test'], device)
        valid_rows, test_rows = (np.asarray(ctx['splits'][name], dtype=int) for name in ('valid', 'test'))
        require(valid_ids == np.asarray(ctx['gdb_ids'])[valid_rows].tolist() and test_ids == np.asarray(ctx['gdb_ids'])[test_rows].tolist(), '評価予測の行順が異なります。')
        entry, raw_valid, raw_test = _family_metrics(sub, [test_pred], [valid_pred], FAMILY, [42])
        n_parameters = sum(p.numel() for p in model.parameters())
        metadata = {'n_parameters': n_parameters, 'best_epoch': best_epoch,
                    'epochs_completed': len(history), 'training_seconds': elapsed + time.perf_counter() - started}
        entry.update(parameter_counts=[n_parameters], model_metadata=[metadata], predictions_file='ViSNet/predictions.npz')
        _write_npz(base / entry['predictions_file'], valid_gdb_ids=np.asarray(valid_ids, np.int64),
            test_gdb_ids=np.asarray(test_ids, np.int64), valid_prediction=raw_valid, test_prediction=raw_test,
            valid_target=np.asarray(sub['y'])[valid_rows], test_target=np.asarray(sub['y'])[test_rows],
            seed_test_predictions=raw_test[None, :, :], target_names=np.asarray([target], dtype='U'),
            target_units=np.asarray(sub['target_units'], dtype='U'))
        write_torch(folder / 'model.pt', {'identity_sha256': experiment_hash, 'model_state': best_state,
            'configuration': cfg, 'target_mean': sub['y_mean'], 'target_scale': sub['y_scale']})
        write_json(folder / 'history.json', history)
        summary = {'status': 'passed', 'experiment_hash': experiment_hash, 'input_manifest': sub['manifest'],
            'configuration': cfg, 'runtime': identity['runtime'], 'models': [entry], 'selected_family': FAMILY,
            'test_used_for_selection': False, 'n_features': None, 'n_targets': 1,
            'input_representation': cfg['model_input'], 'model_reflection_policy': cfg['model_reflection_policy'],
            'reference_scope': 'single_seed_42_per_target; not_five_seed_statistics',
            'geometry_manifest_sha256': graph_context['geometry_manifest']['sha256']}
        _write_csv(base / 'metrics.csv', [{'family': FAMILY, 'split': split, **row}
            for split in ('valid', 'test') for row in entry['seed_metric_summary'][split]])
        write_json(base / 'summary.json', summary)
        artifacts = ['summary.json', 'ViSNet/predictions.npz', 'ViSNet/seed_42/model.pt', 'ViSNet/seed_42/history.json']
        write_json(folder / 'completed.json', {'status': 'passed', 'version': VERSION,
            'identity_sha256': experiment_hash, 'seed': 42, 'target': target,
            'artifact_sha256': {name: sha_file(base / name) for name in artifacts}})
        validate_saved_target(base.parent, ctx['manifest'], cfg)
        print('ViSNet 完了:', target, flush=True)
        return summary
    except BaseException as exc:
        write_json(base / 'summary.json', {'status': 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed',
            'experiment_hash': experiment_hash, 'reason': type(exc).__name__ + ': ' + str(exc)})
        raise
    finally:
        del model, optimizer, loaders
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_training(ctx, graph_context, out, cfg=None):
    cfg = _configuration(cfg, ctx['manifest'].get('synthetic', False))
    return {target: run_target(ctx, graph_context, target, out, cfg) for target in TARGETS}
