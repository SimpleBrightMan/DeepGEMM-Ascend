"""Compare the local-GM AIV1 row pipeline with the native torch_npu MXFP8 operator on one 950DT."""

import argparse
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median, quantiles

import torch
import torch_npu

import deep_gemm
from deep_gemm.testing import bench_msprof


H = 5120
SCALE_BYTES = H // 32
WIRE = H + SCALE_BYTES
STRIDE = 2 * H


@contextmanager
def official_core_limit(count):
    stream = torch.npu.current_stream()
    if count is None:
        yield
        return
    previous = torch.npu.get_stream_limit(stream)
    torch.npu.set_stream_limit(stream, vector_num=count)
    try:
        assert torch.npu.get_stream_limit(stream)['vector_core_num'] == count
        yield
    finally:
        torch.npu.synchronize()
        torch.npu.set_stream_limit(stream, cube_num=previous['cube_core_num'], vector_num=previous['vector_core_num'])


def official(x):
    return torch_npu.npu_dynamic_mx_quant(x, axis=-1, round_mode='rint', dst_type=torch.float8_e4m3fn,
                                          block_size=32, scale_alg=0)


def audit_official_blocks(rows, directory):
    """Read the launched block count rather than inferring it from the stream limit."""
    profiler = torch_npu.profiler
    observed = []
    for limit in (32, None):
        path = directory / ('profile32' if limit else 'profile_default')
        inputs = [make_input(n, 19) for n in rows]
        with official_core_limit(limit):
            for x in inputs:
                official(x)
            torch.npu.synchronize()
            with profiler.profile(activities=[profiler.ProfilerActivity.NPU],
                                  schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                                  on_trace_ready=profiler.tensorboard_trace_handler(str(path)),
                                  experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1)) as p:
                for x in inputs:
                    official(x)
                torch.npu.synchronize()
                p.step()
        records = []
        for f in path.rglob('kernel_details.csv'):
            with f.open(encoding='utf-8-sig', newline='') as stream:
                records.extend(r for r in csv.DictReader(stream) if 'DynamicMxQuant' in r['Name'])
        records.sort(key=lambda r: float(r['Start Time(us)']))
        if len(records) != len(rows):
            raise RuntimeError(f'{path}: expected {len(rows)} quant launches, got {len(records)}')
        for n, record in zip(rows, records):
            observed.append(dict(rows=n, mode='official32' if limit else 'official_default',
                                 block_num=record['Block Num'], core=record['Accelerator Core'], shape=record['Input Shapes']))
    with (directory / 'tiling.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=observed[0])
        writer.writeheader()
        writer.writerows(observed)


def make_input(rows, seed):
    x = torch.randn(rows, H, dtype=torch.float32, generator=torch.Generator().manual_seed(seed))
    x.view(rows, H // 32, 32).mul_(torch.exp2(torch.arange(H // 32) % 17 - 8).view(1, -1, 1))
    x[0, :32] = 0
    # Include values around exponent and E4M3 saturation boundaries.
    x[0, 32:64] = torch.tensor([-1., 1., 1.75, 1.875] * 8)
    return x.bfloat16().npu()


def record_edge_cases(directory):
    # Construct the BF16 bit patterns on CPU so subnormals and NaNs survive input creation.
    cases = {'signed_zeros': [0, 0x8000], 'subnormal_min': [1, 0x8001], 'subnormal_max': [0x007f, 0x807f],
             'min_normal': [0x0080, 0x8080], 'small_normal': [0x0380, 0x8380],
             'max_finite': [0x7f7f, 0xff7f], 'saturation': [0x3fe0, 0x3fe1, 0x3ff0, 0x3fff],
             'negative_zero_with_normal': [0x8000, 0x3f80], 'inf_with_normal': [0x7f80, 0x3f80],
             'nan_with_normal': [0x7fc1, 0x3f80]}
    bits = torch.stack([torch.tensor(pattern)[torch.arange(H) % len(pattern)] for pattern in cases.values()])
    x = bits.to(torch.uint16).view(torch.bfloat16).npu()
    q, s = official(x)
    q = q.cpu().view(torch.uint8)
    s = s.cpu().view(torch.uint8).reshape(len(cases), SCALE_BYTES)
    with (directory / 'edge_cases.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('math', 'case', 'data_mismatch', 'scale_mismatch', 'first_data', 'official_first_data',
                         'first_scale', 'official_first_scale'))
        for grouped in (False, True):
            buf = torch.full((len(cases), STRIDE), 0xa5, device=x.device, dtype=torch.uint8)
            deep_gemm._C._bench_aiv1_mxfp8_quant(x, buf, grouped, grouped, False, False)
            buf = buf.cpu()
            for i, case in enumerate(cases):
                writer.writerow(('grouped' if grouped else 'row', case, (buf[i, :H] != q[i]).sum().item(),
                                 (buf[i, H:WIRE] != s[i]).sum().item(), buf[i, :4].tolist(), q[i, :4].tolist(),
                                 buf[i, H].item(), s[i, 0].item()))


def run_case(rows, args, summary):
    x = make_input(rows, args.seed)
    q, s = official(x)
    assert q.dtype == torch.float8_e4m3fn and q.shape == x.shape
    assert s.element_size() == 1 and tuple(s.shape) == (rows, H // 64, 2)
    ref = q.cpu().view(torch.uint8)
    scale = s.cpu().view(torch.uint8).reshape(rows, SCALE_BYTES)
    with official_core_limit(32):
        limited_q, limited_s = official(x)
        assert torch.equal(ref, limited_q.cpu().view(torch.uint8))
        assert torch.equal(scale, limited_s.cpu().view(torch.uint8).reshape_as(scale))
    buffers = {stride: torch.empty((rows, stride), device=x.device, dtype=torch.uint8) for stride in (STRIDE, WIRE)}
    # At H=5120, grouped quant and stripe rotation are enabled by the EP64 BS256 specialization.
    # Rows=256 also measures one already-ready block using that specialization.
    grouped = rows in (256, 6 * 256)
    variants = {
        'production32': (grouped, grouped, False, False, STRIDE),
        'other_math32': (not grouped, grouped, False, False, STRIDE),
        'compact32': (grouped, grouped, False, False, WIRE),
        'both64': (grouped, grouped, True, False, STRIDE),
        'copy32': (False, grouped, False, True, STRIDE),
    }

    def custom(name):
        math_grouped, swap, both, copy_only, stride = variants[name]
        deep_gemm._C._bench_aiv1_mxfp8_quant(x, buffers[stride], math_grouped, swap, both, copy_only)

    for name, (_, _, _, copy_only, stride) in variants.items():
        buf = buffers[stride]
        buf.fill_(0xa5)
        custom(name)
        actual = buf.cpu()
        if copy_only:
            assert torch.equal(actual[:, :WIRE], x.cpu().view(torch.uint8)[:, :WIRE]), name
        else:
            data_bad = (actual[:, :H] != ref).sum().item()
            scale_bad = (actual[:, H:WIRE] != scale).sum().item()
            if data_bad or scale_bad:
                raise AssertionError(f'rows={rows} {name}: data byte mismatches={data_bad}, scale byte mismatches={scale_bad}')
        if stride > WIRE:
            assert (actual[:, WIRE:] == 0xa5).all().item(), f'{name}: write past packed row'
    print(f'rows={rows} data/scale and row guards passed, production grouped={grouped}', flush=True)

    order = ['production32', 'official32', 'official_default', *list(variants)[1:]]
    for cache in args.caches:
        durations = {name: [] for name in order}
        profiles = {name: [] for name in order}
        for rep in range(args.rounds):
            for name in (order if rep % 2 == 0 else list(reversed(order))):
                is_official = name.startswith('official')
                fn = (lambda: official(x)) if is_official else (lambda: custom(name))
                needle = 'DynamicMxQuant' if is_official else 'aiv1_mxfp8_quant_bench'
                path = args.out / 'samples' / f'{rows}_{name}_{cache}_{rep}.csv'
                with official_core_limit(32 if name == 'official32' else None):
                    p = bench_msprof(fn, kernel_names=needle, num_warmups=args.warmup, num_tests=args.samples,
                                     flush_l2=(cache == 'cold'), barrier_comm_profiling=False, backend='fast', sample_csv=path)
                profiles[name].append(p)
                with path.open(newline='') as f:
                    durations[name].extend(float(r['duration_us']) for r in csv.DictReader(f))
        for name in order:
            us = durations[name]
            assert len(us) == args.samples * args.rounds
            p50 = median(us)
            row = dict(rows=rows, name=name, cache=cache, n=len(us), p50_us=p50,
                       p95_us=quantiles(us, n=100, method='inclusive')[94],
                       useful_GBps=rows * (2 * H + WIRE) / (p50 * 1000),
                       aiv_vec_ratio=mean(p.aiv_vec for p in profiles[name]),
                       aiv_mte2_ratio=mean(p.aiv_mte2 for p in profiles[name]),
                       aiv_mte3_ratio=mean(p.aiv_mte3 for p in profiles[name]))
            summary.append(row)
            print(f"{rows:5d} {cache:5s} {name:16s} {p50:8.3f} us  p95={row['p95_us']:.3f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, nargs='+', default=[256, 1024, 1536, 6144])
    parser.add_argument('--caches', nargs='+', choices=['cold', 'warm'], default=['cold', 'warm'])
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--seed', type=int, default=417)
    parser.add_argument('--audit-tiling', action='store_true', help='also export actual official block counts with kernel_details.csv')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.samples < 2 or args.rounds < 1 or args.warmup < 1:
        parser.error('need positive rows/rounds/warmup and at least two samples')
    if not hasattr(deep_gemm._C, '_bench_aiv1_mxfp8_quant'):
        parser.error('build this benchmark checkout with setup.py build_ext --inplace')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    info = dict(torch=torch.__version__, torch_npu=torch_npu.__version__, device=torch.npu.get_device_name(0),
                cann_home=os.getenv('ASCEND_HOME_PATH'), stream_limit=torch.npu.get_stream_limit(torch.npu.current_stream()),
                hidden=H, group_size=32,
                **{k: v for k, v in vars(args).items() if k != 'out'})
    (args.out / 'config.json').write_text(json.dumps(info, indent=2) + '\n')
    print(info, flush=True)
    record_edge_cases(args.out)
    summary = []
    for rows in args.rows:
        run_case(rows, args, summary)
        with (args.out / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
    if args.audit_tiling:
        audit_official_blocks(args.rows, args.out)


if __name__ == '__main__':
    main()
