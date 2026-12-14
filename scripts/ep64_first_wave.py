"""Package the current commit locally. Only --run contacts the eight hosts."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import tarfile
import time
import uuid

from run_megamoe_ep64 import summarize_rank_samples


REPO = Path(__file__).resolve().parents[1]
MODES = ('base', 'd1', 'b0', 'both')


def git(*args, cwd=REPO):
    return subprocess.check_output(['git', '-c', 'core.autocrlf=false', *args], cwd=cwd)


def package(output):
    """Keep local checkouts, untracked files, Git metadata and site settings out of the tarball."""
    rev = git('rev-parse', 'HEAD').decode().strip()
    git('diff', '--quiet', 'HEAD', '--')
    sources = [(REPO, rev, '', ['setup.py', 'scripts', 'tests', 'csrc', 'deep_gemm', 'LICENSE'])]
    for sub in ('third-party/deep-jit', 'third-party/magic_enum'):
        pin = git('rev-parse', f'{rev}:{sub}').decode().strip()
        if not (REPO / sub / '.git').exists():
            raise RuntimeError(f'Run git submodule update --init -- {sub}')
        sources.append((REPO / sub, pin, sub + '/', ['include']))
    with tarfile.open(output, 'w:gz') as archive:
        for root, commit, prefix, files in sources:
            raw = git('archive', '--format=tar', '--prefix=' + prefix, commit, *files, cwd=root)
            with tarfile.open(fileobj=io.BytesIO(raw)) as src:
                for member in src:
                    if member.isfile():
                        archive.addfile(member, src.extractfile(member))
    return rev


def trace_metrics(rows, mode, balanced):
    """Read v11 CSV rather than the filtered Perfetto tracks. All times in us."""
    def events(family):
        return [r for r in rows if r['family'] == family]

    origin = min(int(r['start_cycle']) for r in events('KERNEL_TIMING'))
    def stamp(r, edge='end_cycle'):
        return (int(r[edge]) - origin) / 1000

    assists = events('AIV0_DISPATCH_D1')
    d1 = [r for r in events('AIV_DISPATCH_SYNC') if r['routed_tile'] == '1']
    a = events('AIC_GMM1_ISSUE')
    waits = [r for r in events('AIC_GMM2_WAIT') if r['shared'] == 'False']
    b0 = [r for r in waits if r['m_block'] == '0']
    b_issues = {(r['core'], r['local_index']): r for r in events('AIC_GMM2_ISSUE')}
    early = 0
    if len(a) == 108:
        early = sum(sum(r['core'] == w['core'] and stamp(r) <= stamp(w, 'start_cycle')
                        for r in a) == 2 for w in b0)
    if assists and (len(assists) != 32 or len({r['core'] for r in assists}) != 32 or d1 or not mode & 1):
        raise ValueError('D1 must have exactly one producer per core')
    if balanced and (len(a) != 108 or len(b0) != 20 or len(assists) != 32 * (mode & 1)
                     or len(d1) + len(assists) != 32 or early != (20 if mode & 2 else 0)):
        raise ValueError(f'Unexpected balanced schedule in mode {mode}: '
                         f'A={len(a)}, B0={len(b0)}, early={early}, assisted={len(assists)}, D1={len(d1)}')
    first_wait = [r for r in events('AIC_GMM1_WAIT') if r['local_index'] == '0']
    first_weights = {r['core']: r for r in events('AIV_GMM1_PROLOGUE_ISSUE') if r['local_index'] == '0'}
    first_a = [r for r in a if r['local_index'] == '0']
    if balanced and (len(first_weights) != 32 or len(first_wait) != 32 or len(first_a) != 32):
        raise ValueError('Incomplete first-wave trace')
    lead = [stamp(r, 'start_cycle') - stamp(first_weights[r['core']], 'start_cycle') for r in first_a]
    sends = events('AIV_COMBINE_URMA_SEND')
    return dict(assisted_cores=len(assists), early_b0_tiles=early,
                first_weight_lead_us=statistics.median(lead) if lead else None,
                first_gmm1_start_us=min((stamp(r, 'start_cycle') for r in first_a), default=None),
                d1_last_submit_us=max((stamp(r) for r in assists + d1), default=None),
                first_gmm1_wait_us=statistics.median(stamp(r)-stamp(r, 'start_cycle') for r in first_wait)
                if first_wait else None,
                b0_last_issue_us=max((stamp(b_issues[w['core'], w['local_index']]) for w in b0), default=None),
                first_urma_submit_us=min((stamp(r) for r in sends), default=None),
                last_urma_submit_us=max((stamp(r) for r in sends), default=None),
                last_cqe_us=max((stamp(r) for r in events('AIV_COMBINE_CQE_WAIT')), default=None))


def summarize(out, args):
    summary = []
    for bs in args.bs:
        for mode in args.modes:
            samples, traces = [], []
            for rank in range(64):
                path = out / f'node{rank // 8}' / f'bs{bs}' / str(mode)
                stem = f'rank{rank:04d}'
                with (path / f'{stem}_msprof.csv').open(newline='') as f:
                    rows = list(csv.DictReader(f))
                durations = [float(r['duration_us']) for r in rows]
                if ([int(r['iteration']) for r in rows] != list(range(1, 31)) or
                        not all(math.isfinite(x) and x > 0 for x in durations)):
                    raise ValueError(f'Invalid PMU samples for {path}/{stem}')
                samples.append(durations)
                with (path / f'{stem}_timer.csv').open(newline='') as f:
                    traces.append(trace_metrics(list(csv.DictReader(f)), mode, args.routing == 'balanced'))
            perf = summarize_rank_samples(samples)
            tag = f'bs{bs}_{MODES[mode]}'
            (out / f'{tag}.json').write_text(json.dumps(dict(perf, traces=traces), indent=2))
            latency = perf['slowest_rank_us']
            if mode == 0:
                baseline = latency['p50']
            row = dict(bs=bs, mode=MODES[mode], p50_us=latency['p50'], p95_us=latency['p95'],
                       delta_us=latency['p50'] - baseline, d1_ranks=sum(t['assisted_cores'] == 32 for t in traces),
                       b0_ranks=sum(t['early_b0_tiles'] == 20 for t in traces))
            for key in traces[0]:
                if key.endswith('_us'):
                    values = [t[key] for t in traces if t[key] is not None]
                    row['trace_median_' + key] = statistics.median(values) if values else None
            summary.append(row)
            print(f"{tag:14s} P50={latency['p50']:.3f} us  P95={latency['p95']:.3f} us  "
                  f"delta={row['delta_us']:+.3f} us  D1={row['d1_ranks']}/64  B0={row['b0_ranks']}/64")
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


def ssh(args, node, command, stdin=False):
    jump = ['-J', args.jump] if args.jump else []
    docker = ['docker', 'exec'] + (['-i'] if stdin else [])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'UpdateHostKeys=no', '-o', 'ServerAliveInterval=30', *jump,
            args.hosts[node], shlex.join([*docker, args.container, 'bash', '-c', command])]


def collect(stream, target):
    # Extract only the three expected result file types. Profiler trees stay on the node.
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for file in archive:
            if not file.isfile() or not re.fullmatch(
                    r'bs[0-9]+/[0-3]/rank[0-9]{4}_(timer\.(csv|json)|msprof\.csv)', file.name):
                raise ValueError(f'Unexpected result {file.name!r}')
            dest = target / file.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open('xb') as f:
                f.write(archive.extractfile(file).read())


def launch(args, out, bundle, digest):
    root = f'{args.root}/{out.name}'
    py = shlex.quote(args.python)
    setup = f'set -e; source {shlex.quote(args.env_file)}; export PATH="$(dirname {py}):$PATH"; '
    setup += 'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" DG_JIT_CACHE_DIR="$PWD/jit" EP_DISABLE_BARRIER_PROFILING=0; '
    setup += 'export HCCL_OP_EXPANSION_MODE=AIV; '

    def remote(node, stage, command, data=None, dest=None):
        log = out / f'node{node}-{stage}.log'
        with log.open('wb') as err:
            result = subprocess.run(ssh(args, node, command, data is not None),
                                    stdin=data if data is not None else subprocess.DEVNULL,
                                    stdout=dest or err, stderr=err,
                                    timeout=args.timeout * (len(args.bs) if stage == 'worker' else 1) + 120)
        if result.returncode:
            raise RuntimeError(f'node {node} {stage} exited {result.returncode}, see {log}')

    def prepare(node):
        path = shlex.quote(f'{root}/node{node}')
        command = (f'set -e; mkdir -p {shlex.quote(root)}; mkdir {path}; cd {path}; '
                   f'cat > source.tar.gz; echo "{digest}  source.tar.gz" | sha256sum -c -; '
                   f'tar xzf source.tar.gz; {setup} command -v msprof; '
                   f'timeout {args.timeout}s bash scripts/build_first_wave.sh {py}')
        with bundle.open('rb') as data:
            remote(node, 'build', command, data=data)
        print(f'node {node} built and imported', flush=True)

    def worker(node):
        path = shlex.quote(f'{root}/node{node}')
        cmd = f'set -e; cd {path}; {setup} '
        cmd += shlex.join(['export', 'WORLD_SIZE=8', f'RANK={node}', f'MASTER_ADDR={args.master_addr}']) + '; '
        for i, bs in enumerate(args.bs):
            cmd += f'export MASTER_PORT={args.port + i}; '
            cmd += shlex.join(['timeout', '-k', '20s', f'{args.timeout}s', args.python,
                               'tests/run_first_wave.py', '--out', f'results/bs{bs}', '--bs', str(bs),
                               '--lead-us', str(args.lead_us), '--routing', args.routing,
                               '--modes', *map(str, args.modes)]) + '; '
        remote(node, 'worker', cmd)
        with (out / f'node{node}.tar.gz').open('w+b') as data:
            remote(node, 'collect', f'cd {path}/results && tar czf - bs*/*/rank*.csv bs*/*/rank*_timer.json',
                   dest=data)
            data.seek(0)
            collect(data, out / f'node{node}')
        print(f'node {node} results collected', flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(prepare, range(8)))
        print(f'Launching EP64 in {root}', flush=True)
        list(pool.map(worker, range(8)))
    summarize(out, args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true')
    p.add_argument('--jump', help='OpenSSH ProxyJump, e.g. user@jump:port')
    p.add_argument('--hosts', nargs=8, help='Eight SSH destinations in node order')
    p.add_argument('--master-addr', help='node 0 address reachable by all containers')
    p.add_argument('--port', type=int, default=29600)
    p.add_argument('--container', default='deepep_test')
    p.add_argument('--root', default='/workspace', help='absolute path inside the container')
    p.add_argument('--env-file', default='/usr/local/Ascend/cann-9.3.0.P257/set_env.sh')
    p.add_argument('--python', default='/usr/local/python3.12.13/bin/python')
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--bs', nargs='+', type=int, default=[32])
    p.add_argument('--routing', choices=['balanced', 'uniform', 'skew'], default='balanced')
    p.add_argument('--lead-us', type=int, default=200000, help='clock alignment lead, 0 disables')
    p.add_argument('--modes', type=int, nargs='+', choices=range(4), default=[0, 1, 2, 3])
    args = p.parse_args()
    if (args.modes[0] != 0 or len(set(args.modes)) != len(args.modes) or
            len(set(args.bs)) != len(args.bs) or any(not 1 <= b <= 32 for b in args.bs)):
        p.error('Use unique modes beginning with 0 and unique BS in 1..32')
    if (not args.root.startswith('/') or args.port <= 0 or args.port + len(args.bs) > 65536 or args.timeout <= 0 or
            (args.lead_us and not 1000 <= args.lead_us <= 10000000)):
        p.error('Invalid root, port, timeout or clock lead')
    if args.run:
        if not args.hosts or len(set(args.hosts)) != 8 or any(h.startswith('-') for h in args.hosts):
            p.error('--run requires eight distinct SSH hosts')
        args.master_addr = args.master_addr or args.hosts[0].split('@')[-1]
    out = REPO / '.megamoe-runs' / (time.strftime('first-wave-%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    print(f'Output: {out}', flush=True)
    bundle = out / 'source.tar.gz'
    rev = package(bundle)
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (out / 'config.json').write_text(json.dumps(dict(vars(args), commit=rev, sha256=digest), indent=2))
    print(f'Packaged {rev} ({bundle.stat().st_size} bytes)', flush=True)
    if args.run:
        launch(args, out, bundle, digest)
    else:
        print('Local package only. Pass --run and --hosts to deploy and run.')


if __name__ == '__main__':
    main()
