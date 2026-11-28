"""One reserved node per arm; finish each paired model before advancing the queue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def peer_ready(job, peer, scope, queue_root):
    status = queue_root / 'arms' / peer / 'status.json'
    if status.exists() and read(status).get('status') == 'failed':
        raise RuntimeError(f'Peer {peer} failed; no next phase will be launched')
    root = Path(job['root'])
    if scope == 'startup':
        path = root / 'startup' / peer / 'ready.json'
        return path.exists() and read(path).get('status') == 'passed'
    path = root / 'runs' / peer / 'status.json'
    return path.exists() and read(path).get('status') == 'complete'


def run(args):
    config = read(args.assignment)
    root = args.assignment.parent
    arm_root = root / 'arms' / args.arm
    arm_root.mkdir(parents=True, exist_ok=True)
    status_path = arm_root / 'status.json'
    peer = 'gt_virtual' if args.arm == 'gt_only' else 'gt_only'
    with open('/tmp/geniedrive-e2e-fresh-20261108.lock', 'a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_path.exists():
            raise FileExistsError('Prior queue attempt exists; do not automatically retry')
        job, scope = {}, 'preflight'
        try:
            probe = subprocess.check_output(['/opt/hyhal/bin/hy-smi', '--showpids'], text=True)
            if 'No KFD PIDs currently running!' not in probe:
                raise RuntimeError('Node occupied; refusing to overlap another workload')
            for job in config['jobs']:
                runtime = Path(job['runtime'])
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(runtime), config['framework']]))
                for scope in ('startup', 'formal'):
                    phase = f"{job['model']}_{scope}"
                    write(status_path, dict(status='running', model=job['model'], scope=scope,
                          arm=args.arm, pid=os.getpid(), updated=time.time()))
                    argv = [config['python'], str(runtime / 'formal.py'), 'run', '--root', job['root'],
                            '--arm', args.arm, '--scope', scope, '--port', str(config['port'])]
                    marker = arm_root / (phase + '.command.json')
                    if marker.exists():
                        raise FileExistsError(marker)
                    write(marker, dict(argv=argv, cwd=str(runtime), started=time.time()))
                    with (arm_root / (phase + '.log')).open('x') as stream:
                        result = subprocess.run(argv, cwd=runtime, env=env, stdout=stream,
                                                stderr=subprocess.STDOUT, check=False)
                    write(arm_root / (phase + '.exit.json'), dict(returncode=result.returncode, ended=time.time()))
                    if result.returncode:
                        raise RuntimeError(f'{phase} exited {result.returncode}')
                    write(status_path, dict(status='waiting_peer', model=job['model'], scope=scope,
                          arm=args.arm, updated=time.time()))
                    deadline = time.monotonic() + (7200 if scope == 'startup' else 7 * 86400)
                    while not peer_ready(job, peer, scope, root):
                        if time.monotonic() > deadline:
                            raise TimeoutError(f'Peer did not finish {phase}; no next job launched')
                        time.sleep(20)
            write(status_path, dict(status='complete', arm=args.arm, updated=time.time()))
        except Exception as exc:
            write(status_path, dict(status='failed', model=job.get('model'), scope=scope,
                  arm=args.arm, error=str(exc), traceback=traceback.format_exc(), updated=time.time()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assignment', type=Path, required=True)
    parser.add_argument('--arm', choices=('gt_only', 'gt_virtual'), required=True)
    run(parser.parse_args())
