"""CPU diagnostics for snapshots of the fused MXFP8 receiver."""

from typing import NamedTuple

import numpy as np


class Snapshot(NamedTuple):
    wire: np.ndarray     # [token, route, hidden + hidden/32], inactive routes zeroed
    shared: np.ndarray | None  # combined shared slot, raw BF16
    output: np.ndarray  # raw BF16 or FP32


FIELDS = ('data_bytes', 'scale_bytes', 'output_bits_elements', 'grouped_nonfinite',
          'staged_nonfinite', 'shared_bf16_elements')


def nonfinite(bits):
    mask = 0x7f80 if bits.dtype == np.uint16 else 0x7f800000
    return (bits & mask) == mask


def differences(a, b):
    hidden = a.output.shape[1]
    count = np.count_nonzero
    return [count(a.wire[:, :, :hidden] != b.wire[:, :, :hidden]),
            count(a.wire[:, :, hidden:] != b.wire[:, :, hidden:]),
            count(a.output != b.output), count(nonfinite(a.output)), count(nonfinite(b.output)),
            count(a.shared != b.shared) if a.shared is not None else 0]


def as_float(bits):
    if bits.dtype == np.uint16:
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return bits.view(np.float32)


def reduce_snapshot(snap, valid):
    """Unscaled E4M3FN -> E8M0 multiply -> FP32 additions in slot order, then shared."""
    codes = np.arange(256)
    exp, frac = (codes >> 3) & 15, codes & 7
    table = np.ldexp(np.where(exp == 0, frac, 8 + frac), np.maximum(exp, 1) - 10)
    table = np.where(codes & 128, -table, table).astype(np.float32)
    table[[127, 255]] = np.nan
    tokens, hidden = snap.output.shape
    expected = np.empty_like(snap.output)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        for start in range(0, tokens, 32):
            sl = slice(start, min(tokens, start + 32))
            total = np.zeros((sl.stop - start, hidden), dtype=np.float32)
            for slot in range(valid.shape[1]):
                wire = snap.wire[sl, slot]
                data = table[wire[:, :hidden]].reshape(len(wire), -1, 32)
                scale = wire[:, hidden:]
                values = np.ldexp(data, scale.astype(np.int16)[:, :, None] - 127)
                values[scale == 255] = np.nan
                np.add(total, values.reshape(total.shape), out=total, where=valid[sl, slot, None])
            if snap.shared is not None:
                total += as_float(snap.shared[sl])
            bits = total.view(np.uint32)
            if expected.dtype == np.uint16:
                rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
                rounded[np.isnan(total)] = 0x7fc0
                expected[sl] = rounded.astype(np.uint16)
            else:
                expected[sl] = bits
    return expected


def failure_detail(a, b, valid, rms_norm):
    # Keep the exact kernel-to-kernel comparison. The host replay diagnoses finite outputs.
    bad = (a.output != b.output) | nonfinite(a.output) | nonfinite(b.output)
    lines = []
    if not bad.any():
        wire_bad = (a.wire != b.wire).any(axis=2)
        t, slot = np.unravel_index(wire_bad.argmax(), wire_bad.shape)
        off = int((a.wire[t, slot] != b.wire[t, slot]).argmax())
        return [f'first wire difference token={t} slot={slot} byte={off} grouped={a.wire[t,slot,off]} staged={b.wire[t,slot,off]}']
    t, c = np.unravel_index(bad.argmax(), bad.shape)
    lines.append(f'affected_tokens={bad.any(axis=1).sum()} first_token={t} channel={c} owner=AIV{t % 2} core={(t % 64) // 2}')
    for name, snap in (('grouped', a), ('staged', b)):
        shared = 'none' if snap.shared is None else hex(int(snap.shared[t, c]))
        data_scales = [(int(snap.wire[t, s, c]), int(snap.wire[t, s, snap.output.shape[1] + c // 32]))
                       for s in np.flatnonzero(valid[t])]
        lines.append(f'{name} output_bits={hex(int(snap.output[t,c]))} shared_bf16={shared} route_(data,scale)={data_scales}')
        if not rms_norm:
            expected = reduce_snapshot(snap, valid)
            finite = ~nonfinite(expected) & ~nonfinite(snap.output)
            lines.append(f'{name} cpu_reduce_bits={hex(int(expected[t,c]))} '
                         f'finite_bit_mismatches={np.count_nonzero(finite & (expected != snap.output))} '
                         f'finite_status_mismatches={np.count_nonzero(nonfinite(expected) != nonfinite(snap.output))} '
                         f'cpu_nonfinite={np.count_nonzero(nonfinite(expected))}')
    return lines
