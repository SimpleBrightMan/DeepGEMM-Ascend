"""Single-card ablation from xdnjust/ep64-aiv1-combine, with ready rows in local GM."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles

import torch
import torch_npu
import deep_gemm
from deep_gemm.testing import bench_msprof

H, WIRE, STRIDE = 5120, 5280, 10240
CASES = {'grouped': 1, 'staged_f32': 2, 'staged_bf16': 3, 'staged_cast_sat': 4,
         'grouped25': 1, 'staged_bf16_25': 3}


def invoke(x, y, name, swap=False):
    deep_gemm._C._bench_aiv1_mxfp8_quant(x, y, CASES[name], swap, name.endswith('25'), False)


def official(x):
    return torch_npu.npu_dynamic_mx_quant(x, axis=-1, block_size=32, scale_alg=0,
                                          round_mode='rint', dst_type=torch.float8_e4m3fn)


def verify(x, tag, checks, variants, swap=False):
    rows = x.shape[0]
    y = torch.empty((rows, STRIDE), dtype=torch.uint8, device=x.device)
    y.fill_(0xa5)
    invoke(x, y, 'grouped', swap)
    actual = y.cpu()
    assert (actual[:, WIRE:] == 0xa5).all().item()
    ref = actual[:, :WIRE].contiguous()
    for name in variants:
        if name == 'grouped':
            continue
        y.fill_(0x55)
        invoke(x, y, name, swap)
        data = y.cpu()
        assert (data[:, WIRE:] == 0x55).all().item(), (tag, name, 'guard')
        bad_q = (data[:, :H] != ref[:, :H]).sum().item()
        bad_s = (data[:, H:WIRE] != ref[:, H:]).sum().item()
        checks.append((tag, name, bad_q, bad_s))
        if bad_q or bad_s:
            print(f'{tag} {name}: mismatched bytes data={bad_q} scale={bad_s}', flush=True)
    return ref


def edge_inputs():
    # Each possible BF16 bit pattern participates in an MX32 group. Vary the
    # other group members to cover different shared exponents and signed zeros.
    u = torch.arange(65536, dtype=torch.int32)
    u = torch.cat((u, torch.zeros((-len(u)) % (H // 32), dtype=u.dtype)))
    for name, peak in [('self', None), ('unit', 0x3f80), ('max', 0x7f7f), ('tiny', 0x0080), ('nan', 0x7fc1)]:
        bits = u[:, None].repeat(1, 32)
        if peak is not None:
            bits[:, -1] = peak
        yield name, bits.reshape(-1, H).to(torch.uint16).view(torch.bfloat16).npu()


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    stream = torch.npu.current_stream()
    original_limit = torch.npu.get_stream_limit(stream)
    checks, results = [], []
    variants = (['grouped', 'grouped25', 'staged_bf16', 'staged_bf16_25'] if args.ub_sweep
                else ['grouped', 'staged_f32', 'staged_bf16', 'staged_cast_sat'])
    for tag, x in edge_inputs():
        verify(x, tag, checks, variants)
    for rows in args.rows:
        generator = torch.Generator().manual_seed(417)
        x = torch.randn((rows, H), generator=generator)
        x.view(rows, H // 32, 32).mul_(torch.exp2(torch.arange(H // 32) % 17 - 8).view(1, -1, 1))
        x[0, :32] = 0
        x[0, 32:64] = torch.tensor([-1., 1., 1.75, 1.875] * 8)
        x = x.bfloat16().npu()
        swap = rows in (256, 1536)
        ref = verify(x, f'random-{rows}', checks, variants, swap)
        q, s = official(x)
        assert torch.equal(q.cpu().view(torch.uint8), ref[:, :H])
        assert torch.equal(s.cpu().view(torch.uint8).reshape(rows, -1), ref[:, H:])
        with (args.out / 'checks.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('input', 'variant', 'data_mismatch', 'scale_mismatch'))
            writer.writerows(checks)
        valid = [n for n in variants if not any(name == n and (qbad or sbad) for _, name, qbad, sbad in checks)]
        print('rows', rows, 'byte-exact vs grouped:', valid, flush=True)
        if args.check_only:
            continue
        y = torch.empty((rows, STRIDE), dtype=torch.uint8, device=x.device)
        order = valid if args.ub_sweep else valid + ['official32']
        samples = {name: [] for name in order}
        for rep in range(args.rounds):
            for name in (order if rep % 2 == 0 else list(reversed(order))):
                path = args.out / 'samples' / f'{rows}-{name}-{rep}.csv'
                if name == 'official32':
                    torch.npu.set_stream_limit(stream, vector_num=32)
                try:
                    fn = (lambda: official(x)) if name == 'official32' else (lambda: invoke(x, y, name, swap))
                    needle = 'DynamicMxQuant' if name == 'official32' else 'aiv1_mxfp8_quant_bench'
                    bench_msprof(fn, kernel_names=needle, num_tests=args.samples, num_warmups=10, flush_l2=True,
                                 barrier_comm_profiling=False, backend='fast', sample_csv=path)
                finally:
                    if name == 'official32':
                        torch.npu.synchronize()
                        torch.npu.set_stream_limit(stream, cube_num=original_limit['cube_core_num'],
                                                   vector_num=original_limit['vector_core_num'])
                with path.open(newline='') as f:
                    samples[name].extend(float(row['duration_us']) for row in csv.DictReader(f))
        for name, times in samples.items():
            assert len(times) == args.samples * args.rounds
            results.append(dict(rows=rows, variant=name, n=len(times), p50_us=median(times),
                                p95_us=quantiles(times, n=100, method='inclusive')[94]))
            print(results[-1], flush=True)
        with (args.out / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    (args.out / 'config.json').write_text(json.dumps(dict(device=torch.npu.get_device_name(0),
        torch_npu=torch_npu.__version__, rows=args.rows, samples=args.samples, rounds=args.rounds,
        input_dtype='bfloat16', group=32, cache='cold', ub_stages=[11, 25] if args.ub_sweep else [11], scratch=256), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, nargs='+', default=[256, 1536, 6144])
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--ub-sweep', action='store_true', help='compare 11 and 25 UB slots with the quantizer held fixed')
    args = parser.parse_args()
    if min(args.rows) < 1 or args.samples < 2 or args.rounds < 1:
        parser.error('need positive rows/rounds and at least two samples')
    run(args)
