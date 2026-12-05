"""Run matching BF16 and optimized MXFP8 Flash workloads on eight 8-NPU nodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
from datetime import datetime

import run_megamoe_ep64 as runner


def stage_runtime(args, directory):
    """Stage the supplied master runtime, including its native extension and JIT headers."""
    root = args.runtime.resolve()
    if len(list((root / 'deep_gemm').glob('_C*.so'))) != 1:
        raise ValueError(f'Expected one built _C extension in {root}/deep_gemm')
    for entry in ('deep_gemm/include/deep_gemm/mega_moe.hpp', 'tests/test_mega_moe.py'):
        if not (root / entry).is_file():
            raise FileNotFoundError(root / entry)
    archive = directory / 'runtime.tar.gz'
    def select(info):
        return None if '__pycache__' in Path(info.name).parts or info.name.endswith('.pyc') else info
    with tarfile.open(archive, 'w:gz', dereference=True) as out:
        for entry in ('deep_gemm', 'tests'):
            out.add(root / entry, arcname=entry, filter=select)
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    target = Path(args.repo) / '.megamoe-runs' / 'code' / f'prebuilt-{digest}'
    py = shlex.quote(args.python)
    check = shlex.quote('import deep_gemm,pathlib; assert pathlib.Path(deep_gemm._C.__file__).resolve().parent == pathlib.Path.cwd()/"deep_gemm"')
    prefix = 'source ' + shlex.quote(args.env_file) + '\n' if args.env_file else ''
    cmd = f'''set -e
target={shlex.quote(str(target))}
mkdir -p "$(dirname "$target")"
t=$(mktemp -d "$(dirname "$target")/.receive.XXXXXXXX")
trap 'rm -rf -- "$t"' EXIT
cat > "$t/package.tgz"
echo "{digest}  $t/package.tgz" | sha256sum -c - >/dev/null
if ! test -d "$target"; then
    mkdir "$t/tree"
    tar -xzf "$t/package.tgz" -C "$t/tree"
    mv -T "$t/tree" "$target" || test -d "$target"
fi
{prefix}cd "$target"
export PYTHONPATH="$PWD${{PYTHONPATH:+:$PYTHONPATH}}"
{py} -c {check}
'''
    for index, host in enumerate(args.hosts):
        with archive.open('rb') as f:
            subprocess.run(runner.shell(host, cmd, local=index == 0), stdin=f, check=True)
    (directory / 'runtime.json').write_text(json.dumps({'sha256': digest, 'source': str(root), 'snapshot': str(target)}))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hosts', required=True, nargs=8, help='master address first, then seven SSH hosts')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]), help='absolute writable path on all nodes')
    parser.add_argument('--runtime', type=Path, help='prebuilt master runtime containing deep_gemm/ and tests/; otherwise build the Git HEAD')
    parser.add_argument('--env-file', help='absolute environment script available on each node')
    parser.add_argument('--python', default='python3')
    parser.add_argument('--num-tokens', nargs='+', type=int, default=[64, 256, 1024])
    parser.add_argument('--routing', choices=['balanced','uniform','skew'], default='balanced')
    parser.add_argument('--timer', type=int, choices=(0,1), default=0)
    parser.add_argument('--port', type=int, default=29640)
    parser.add_argument('--timeout', type=int, default=3600)
    args = parser.parse_args()
    if (len(set(args.hosts)) != 8 or not Path(args.repo).is_absolute() or
        not all(0 < bs <= 4096 for bs in args.num_tokens) or not 0 < args.port < 65535 or args.timeout <= 0):
        parser.error('check distinct hosts, absolute repo path, token counts, port and timeout')
    args.num_processes = 8
    root = Path.cwd() / ('ep64-combine-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir()
    runtime = stage_runtime(args, root) if args.runtime else runner.prepare_code(args, root)
    for index, mode in enumerate(('bf16', 'mxfp8')):
        # The worker launcher uses the final component for its remote output directory.
        directory = root / f'{root.name}-{mode}'
        directory.mkdir()
        os.environ.update(DG_MEGA_MOE_LL_COMBINE=mode, DG_LL_FP8_COMBINE=str(index), DG_LL_COMBINE_PROFILE_SYNC='0')
        args.port += index
        (directory / 'config.json').write_text(json.dumps(
            {**vars(args), 'runtime': str(runtime), 'combine': mode}, default=str, indent=2))
        print(f'{mode}: {directory}', flush=True)
        runner.launch(args, directory, runtime)
        runner.verify(args, directory)
    print(f'Verified both sets of 64 ranks in {root}', flush=True)


if __name__ == '__main__':
    main()
