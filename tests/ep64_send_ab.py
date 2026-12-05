"""Reference route tables for the balanced EP64 BS256 sender experiment."""

import hashlib
import json


def check_on_all_ranks(group, check, *args):
    """Propagate a single rank's capture or reference failure before the next collective kernel."""
    import torch
    import torch.distributed as dist

    error = None
    result = None
    try:
        result = check(*args)
    except Exception as exc:
        error = exc
    failed = torch.tensor([int(error is not None)], dtype=torch.int32, device='npu')
    dist.all_reduce(failed, group=group)
    if failed.item():
        if error is not None:
            raise error
        raise RuntimeError('Sender capture validation failed on a peer. See its worker.log')
    return result


def validate_routes(words, rank):
    """Check all 1,536 peer addresses against the actual balanced input before replay."""
    if not 0 <= rank < 64 or not isinstance(words, list) or len(words) != 6 * 256:
        raise ValueError(f'Invalid BS256 route table for rank {rank}')
    seen = set()
    for index, word in enumerate(words):
        if type(word) is not int or word < 0:
            raise ValueError(f'Invalid route word at rank {rank}, row {index}')
        expert, row = divmod(index, 256)
        peer, combine_slot = divmod(word, 1 << 24)
        topk_slot, token = divmod(combine_slot, 256)
        # Each source contributes four rows/expert. Dispatch permutes 256 rows with stride 5.
        expected_peer = (5 * row % 256) // 4
        route = token * 6 + topk_slot
        expected_expert = (route % 64) * 6 + (route // 64) % 6
        if (peer != expected_peer or topk_slot >= 6 or expected_expert != rank * 6 + expert or word in seen):
            raise ValueError(f'Unexpected destination on rank {rank}, block {expert}, row {row}: '
                             f'peer={peer}, slot={combine_slot}, expected peer={expected_peer}')
        seen.add(word)


def reference_path(directory, rank):
    return directory / f'rank{rank:04d}_send_routes.json'


def load_reference(directory, rank, mode):
    path = reference_path(directory, rank)
    ref = json.loads(path.read_text(encoding='utf-8'))
    if (ref['rank'], ref['mode'], ref['offset']) != (rank, mode, 0):
        raise ValueError(f'Mismatched reference in {path}')
    validate_routes(ref['route_words'], rank)
    return ref


def record_real_capture(case, directory, rank, mode, offset, reference):
    import deep_gemm
    import torch

    buf = case.buffer
    words = deep_gemm._C._get_mega_moe_send_routes(
        buf.handle, buf.num_experts, buf.num_max_tokens_per_rank, buf.num_topk, buf.hidden,
        buf.intermediate_hidden, buf.num_shared_experts, 6 * 256).tolist()
    validate_routes(words, rank)
    # Compare raw BF16 bits, including NaN payloads. The collector runs outside all timing windows.
    digest = hashlib.sha256(case.y.view(torch.int16).cpu().contiguous().numpy().tobytes()).hexdigest()
    if reference is not None and digest != reference['output_sha256']:
        raise ValueError(f'{mode} row-owner offset {offset} changed the real output on rank {rank}')
    path = reference_path(directory, rank)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(rank=rank, mode=mode, offset=offset, output_sha256=digest,
                                   route_words=words), separators=(',', ':')), encoding='utf-8')
    tmp.replace(path)
