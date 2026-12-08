"""QM9公式注意リストを先に除外し、GDB ID順で先頭N分子を選ぶ共通規則。"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np

OFFICIAL_URL = 'https://ndownloader.figshare.com/files/3195404'
OFFICIAL_SHA256 = '3aa5115d540b356de94791d4a74c3bf1ed91c469ecf52a4f5d7cc0506fe02e24'
POLICY = 'exclude_official_uncharacterized_before_first_n'
QM9_MAX_GDB_ID = 133885
N_MOLECULES = 10000
SPLIT_SEED = 42

@lru_cache(maxsize=1)
def load_official_ids():
    data = Path(__file__).with_name('uncharacterized_official.txt').read_bytes()
    if hashlib.sha256(data).hexdigest() != OFFICIAL_SHA256:
        raise ValueError('公式の構造整合性注意リストのSHA256が一致しません。')
    ids = frozenset(int(line.split()[0]) for line in data.decode().splitlines()
        if line.split() and line.split()[0].isdigit())
    if len(ids) != 3054:
        raise ValueError('公式の構造整合性注意リストの件数が一致しません。')
    return ids

def assert_admissible_ids(ids, context='共通入力'):
    ids = list(ids)
    if any(isinstance(gid, (bool, np.bool_)) or int(gid) != gid or not 1 <= int(gid) <= QM9_MAX_GDB_ID for gid in ids):
        raise ValueError(f'{context}: GDB IDはQM9の有効な正整数である必要があります。')
    bad = sorted(set(map(int, ids)) & load_official_ids())
    if bad:
        raise ValueError(f'{context}: 公式注意リストの分子が混入しています: {bad}')

def select_first_allowed_ids(count=10000):
    count = int(count)
    official = load_official_ids()
    if not 1 <= count <= QM9_MAX_GDB_ID - len(official):
        raise ValueError('公式注意リスト除外後のQM9件数を超える指定です。')
    chosen = []
    for gid in range(1, QM9_MAX_GDB_ID + 1):
        if gid not in official:
            chosen.append(gid)
            if len(chosen) == count:
                break
    assert_admissible_ids(chosen, '先頭N分子の選定')
    return chosen

def policy_manifest(count=10000):
    ids = select_first_allowed_ids(count)
    return {'policy': POLICY, 'official_url': OFFICIAL_URL,
        'official_sha256': OFFICIAL_SHA256, 'official_count': len(load_official_ids()),
        'selection': 'exclude official list first; ascending GDB ID; take first N',
        'n_selected': len(ids), 'largest_selected_gdb_id': max(ids),
        'applies_to': ['prediction', 'all_comparison_methods', 'basis_fitting',
            'column_selection', 'scaling', 'group_removal', 'stress_test'],
        'unresolved_nonlisted_policy': 'block; do not silently drop or replace',
        'split': 'default_rng(42) permutation of selected sorted IDs; 80/10/10'}

def make_dataset_spec():
    """論文共通の10000件と8000/1000/1000分割をIDで固定する。"""
    ids = select_first_allowed_ids(N_MOLECULES)
    order = np.random.default_rng(SPLIT_SEED).permutation(len(ids)).tolist()
    rows = {'train': order[:8000], 'valid': order[8000:9000], 'test': order[9000:]}
    result = {'schema_version': 1, 'dataset_policy': policy_manifest(N_MOLECULES),
        'gdb_ids': ids, 'split_seed': SPLIT_SEED,
        'splits': rows,
        'splits_by_gdb_id': {name: [ids[i] for i in r] for name, r in rows.items()},
        'index_definition': 'zero-based row in gdb_ids; never GDB ID minus 1',
        'excluded_gdb_ids_in_scanned_range': sorted(load_official_ids() & set(range(1, max(ids)+1)))}
    result['dataset_spec_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return result
