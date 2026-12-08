"""Stage entry point with an exclusive local lock and verified, fixed input bytes."""
import argparse
import fcntl
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=('preflight', 'prediction', 'ablation', 'stress', 'report'), required=True)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--job', required=True, type=Path)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--backend', choices=('drive', 'disk'), required=True)
    args = p.parse_args()
    import fresh_cloud
    from fresh_session import DiskBridge, MARKER
    from fresh_input import snapshot
    from fresh_store import FreshStore
    from fresh_worker import execute
    expected = (args.job / MARKER).read_bytes()
    if json.loads(expected)['run_id'] != args.output.name or args.job.name != args.output.name:
        raise ValueError('作業領域と結果の実行IDが一致しません。')
    bridge = fresh_cloud if args.backend == 'drive' else DiskBridge(args.output)
    with (args.job / 'worker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('このランタイムで同じ実行IDの段階がすでに動作しています。') from None
        inputs = snapshot(args.input, args.job / 'inputs')
        store = FreshStore(args.job / 'transfer', args.output, bridge)
        from trace3d_next.core import digest, run_identity
        config = json.loads(args.config.read_bytes())
        results = args.job / 'results' / digest(run_identity(config))[:20]
        results.mkdir(parents=True, exist_ok=True)
        (results / MARKER).write_bytes(expected)
        execute(args.stage, inputs, args.job, config, store)


if __name__ == '__main__':
    main()
