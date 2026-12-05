#!/usr/bin/env bash
# Launch from the node0 host. All containers see the same checkout and results.
# --quant-ab compares grouped and staged MXFP8 and writes quant-ep64.txt.
# SEND_AB=1 collects BS256 real/replay sender traces with row-owner offsets 0 and 16.
# DG_LL_COMBINE_OPTIMIZED_SEND=0 selects the original real BS256 MXFP8 sender.
set -eo pipefail

if [[ ${1:-} == --quant-ab ]]; then
    export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
    export BS_LIST="${BS_LIST:-256 1024}" MXFP8_ONLY=1 SEND_AB=0 DG_LL_COMBINE_OPTIMIZED_SEND=1
fi

nodes=(141.61.54.180 141.61.54.176 141.61.54.172 141.61.54.168
       141.61.54.220 141.61.54.216 141.61.54.212 141.61.54.208)
repo=${REPO_DIR:-/mnt/share/t00953803/DeepGEMM-Ascend}
logs=${LOG_DIR:-$repo/ep64_logs}
container=${CONTAINER_NAME:-deepep_test}
worker_runtime=${WORKER_RUNTIME:-container}
cann=${CANN_ENV:-/usr/local/Ascend/cann-9.3.0.P257/set_env.sh}
python=${PY_BIN:-/usr/local/python3.12.13/bin/python}
base_port=${BASE_PORT:-29600}
send_ab=${SEND_AB:-0}
optimized_send=${DG_LL_COMBINE_OPTIMIZED_SEND:-1}
staged=${DG_LL_COMBINE_STAGED_QUANT:-0}
check_staged=${CHECK_STAGED_QUANT:-0}
mxfp8_only=${MXFP8_ONLY:-1}
timer=${ENABLE_TIMER:-$send_ab}
skip_build=${SKIP_BUILD:-0}  # Set to 1 to reuse the shared checkout's native _C extension.
sync=${PROFILE_SYNC:-${DG_LL_COMBINE_PROFILE_SYNC:-0}}
routing=${ROUTING:-balanced}
check_sender=0
if [[ $send_ab == 1 ]]; then
    optimized_send=0  # This report groups senders by their original fixed row ownership.
    num_variants=8
    read -ra batches <<< "${BS_LIST:-256}"
else
    num_variants=2
    if [[ $mxfp8_only == 1 ]]; then num_variants=1; fi
    read -ra batches <<< "${BS_LIST:-64 256 1024}"
    if [[ $optimized_send == 1 && " ${batches[*]} " == *" 256 "* ]]; then check_sender=1; fi
fi

load_env() {
    export http_proxy=http://141.1.171.5:55667 https_proxy=http://141.1.171.5:55667
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    local peers
    peers=$(IFS=,; echo "${nodes[*]}")
    export no_proxy="localhost,127.0.0.1,::1,$peers${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
    export NO_PROXY="$no_proxy"
    source "$cann"
    export PATH="$(dirname "$python"):$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    cd "$repo"
}

run_on_node() {
    local node=$1 inner remote
    shift
    printf -v inner '%q ' env "REPO_DIR=$repo" "LOG_DIR=$logs" "CANN_ENV=$cann" "PY_BIN=$python" \
        "BASE_PORT=$base_port" "BS_LIST=${batches[*]}" "ROUTING=$routing" \
        "ENABLE_TIMER=$timer" "PROFILE_SYNC=$sync" "SKIP_BUILD=$skip_build" "SEND_AB=$send_ab" \
        "DG_LL_COMBINE_OPTIMIZED_SEND=$optimized_send" \
        "DG_LL_COMBINE_STAGED_QUANT=$staged" "CHECK_STAGED_QUANT=$check_staged" "MXFP8_ONLY=$mxfp8_only" \
        bash "$repo/scripts/run_ep64_fp8_combine.sh" "$@"
    if [[ $worker_runtime == host ]]; then
        printf -v remote 'bash -lc %q' "$inner"
    else
        printf -v remote 'docker exec %q bash -lc %q' "$container" "$inner"
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no "${nodes[node]}" "$remote"
}

build_extension() {
    for dep in third-party/deep-jit third-party/magic_enum; do
        if [[ ! -d "$dep/include" ]]; then
            git submodule update --init -- "$dep"
        fi
    done
    local toolchain="${ASCEND_HOME_PATH}/tools/hcc/bin/$(uname -m)-target-linux-gnu"
    if [[ -z ${CXX:-} && -x "$toolchain-g++" ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
        export CXX="$toolchain-g++" CC="${CC:-$toolchain-gcc}"
        if [[ -f /usr/include/elfutils/libdwfl.h ]]; then export CPATH="${CPATH:+$CPATH:}/usr/include"; fi
    fi
    local -a build_args=(build_ext --inplace)
    # Host-header edits can be missed by non-Ninja builds.
    if [[ $send_ab == 1 || $staged == 1 || $check_staged == 1 ]]; then
        build_args+=(--force)
    elif [[ $check_sender == 1 ]]; then
        local extension=deep_gemm/_C$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
        if [[ csrc/jit_kernels/mega_moe.hpp -nt $extension ]] || ! LC_ALL=C grep -aFqs DG_LL_COMBINE_OPTIMIZED_SEND "$extension"; then
            build_args+=(--force)
        fi
    fi
    DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$python" setup.py "${build_args[@]}"
}

prepare_extension() {
    load_env
    exec 9>"$logs/.build.lock"
    if [[ $skip_build == 1 ]]; then
        flock -s 9
        echo "SKIP_BUILD=1: loading the existing native extension from $repo/deep_gemm"
    else
        flock 9
        build_extension
    fi
    local extension
    extension=$("$python" -c 'import pathlib,deep_gemm; p=pathlib.Path(deep_gemm._C.__file__).resolve(); assert p.parent == pathlib.Path.cwd()/"deep_gemm", p; print(p)') || {
        echo "Could not load _C from $repo/deep_gemm. Use SKIP_BUILD=0 to build it on node0." >&2
        return 1
    }
    echo "$extension"
    if [[ $staged == 1 || $check_staged == 1 ]]; then
        "$python" -c 'from deep_gemm._C import _get_mxfp8_wire_rows' || {
            echo "Staged quant requires this branch's _C. Use SKIP_BUILD=0." >&2; return 1
        }
    fi
    if [[ $check_sender == 1 ]] && ! LC_ALL=C grep -aFq DG_LL_COMBINE_OPTIMIZED_SEND "$extension"; then
        echo "The native extension lacks the BS256 sender selector. Rebuild with SKIP_BUILD=0." >&2
        return 1
    fi
    if [[ $send_ab == 1 ]]; then
        "$python" -c 'from deep_gemm._C import _get_mega_moe_send_routes, _set_mega_moe_replay_routes' || {
            echo "SEND_AB requires the send-route bindings. Rebuild the current checkout with SKIP_BUILD=0." >&2
            return 1
        }
    fi
}

run_case() {
    local node=$1 ts=$2 mode=$3 kind=$4 offset=$5 port=$6
    local tag="node${node}_${ts}" dir="$logs/$ts" logfile
    local -a options=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 384
                      --num-topk 6 --num-shared-experts 1 --activation-clamp 10 --low-latency 1 --skip-baseline
                      --routing "$routing" --num-tokens "${batches[@]}" --output-tag "$tag")
    export MASTER_PORT="$port" DG_MEGA_MOE_LL_COMBINE="$mode" DG_LL_COMBINE_PROFILE_SYNC="$sync"
    export DG_LL_FP8_COMBINE=0 DG_LL_COMBINE_SEND_REPLAY=0 DG_LL_COMBINE_SEND_OFFSET="$offset"
    export DG_LL_COMBINE_OPTIMIZED_SEND="$optimized_send"
    if [[ $mode == mxfp8 ]]; then export DG_LL_FP8_COMBINE=1; fi
    export DG_LL_COMBINE_STAGED_QUANT="$staged"
    if [[ $mode == mxfp8 && $optimized_send == 1 && $send_ab == 0 ]]; then
        export DG_LL_COMBINE_GROUPED_QUANT=1
    fi
    if [[ $mode == mxfp8 && $check_staged == 1 ]]; then options+=(--check-staged-quant); fi
    if [[ $send_ab == 1 ]]; then
        local root="$dir/send_ab" variant="${mode}_${kind}_offset${offset}"
        local out="$root/$variant/node$node"
        mkdir -p "$out"
        options+=(--send-ab --samples-dir "$out/samples" --timer-dir "$out/timer")
        if [[ $kind == replay ]]; then
            export DG_LL_COMBINE_SEND_REPLAY=1
            options+=(--send-ab-reference-dir "$root/bf16_real_offset0/node$node/timer")
        elif [[ $offset == 16 ]]; then
            options+=(--send-ab-reference-dir "$root/${mode}_real_offset0/node$node/timer")
        fi
        logfile="$out/worker.log"
        echo "SEND_AB $variant node$node port=$port"
    else
        if [[ $mode == mxfp8 && $check_sender == 1 ]]; then
            options+=(--check-optimized-send)
        fi
        options+=(--samples-dir "$dir/${mode}_samples_$tag")
        if [[ $timer == 1 ]]; then options+=(--timer-dir "$dir/${mode}_timer_$tag"); fi
        logfile="$dir/${mode}_$tag.log"
    fi
    if [[ $node == 0 ]]; then
        "$python" -u tests/test_mega_moe.py "${options[@]}" 2>&1 | tee "$logfile"
    else
        "$python" -u tests/test_mega_moe.py "${options[@]}" > "$logfile" 2>&1
    fi
}

worker() {
    local node=$1 ts=$2
    [[ $node =~ ^[0-7]$ && $ts =~ ^[a-zA-Z0-9_-]+$ ]] || return 2
    load_env
    export MASTER_ADDR="${nodes[0]}" WORLD_SIZE=8 RANK="$node"
    export DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1200
    export DG_JIT_CACHE_DIR=/tmp/dg_jit_cache_ep64 EP_DISABLE_BARRIER_PROFILING=0
    mkdir -p "$DG_JIT_CACHE_DIR"
    local header=/usr/include/c++/12/bits/stl_pair.h shim=/tmp/dg_stdlib_shim tmp
    if [[ -f $header ]]; then
        mkdir -p "$shim/bits"
        tmp=$(mktemp "$shim/bits/.stl_pair.XXXXXXXX")
        sed 's/pair\& operator=(const pair\&) = delete;/\/\/ patched for bisheng c++20/' "$header" > "$tmp"
        chmod 644 "$tmp"
        mv -f "$tmp" "$shim/bits/stl_pair.h"
        export CPLUS_INCLUDE_PATH="$shim${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi

    mkdir -p "$logs/$ts"
    if [[ $send_ab == 0 ]]; then
        if [[ $mxfp8_only == 1 ]]; then
            run_case "$node" "$ts" mxfp8 real 0 "$base_port"
            return
        fi
        run_case "$node" "$ts" bf16 real 0 "$base_port"
        sleep 5
        run_case "$node" "$ts" mxfp8 real 0 "$((base_port + 1))"
        return
    fi
    local mode kind offset port=$base_port
    for mode in bf16 mxfp8; do
        for kind in real replay; do
            for offset in 0 16; do
                run_case "$node" "$ts" "$mode" "$kind" "$offset" "$port"
                port=$((port + 1))
            done
        done
    done
}

summarize() {
    local ts=$1
    if [[ $send_ab == 1 ]]; then
        "$python" "$repo/scripts/report_ep64_send_ab.py" "$logs/$ts/send_ab"
        return
    fi
    echo "MXFP8 DG_LL_COMBINE_OPTIMIZED_SEND=$optimized_send DG_LL_COMBINE_STAGED_QUANT=$staged"
    "$python" - "$logs/$ts" "$ts" "$mxfp8_only" "${batches[@]}" <<'PY'
from pathlib import Path
import math
import re
import sys

directory, ts, mxfp8_only, *batch_args = sys.argv[1:]
batches = [int(x) for x in batch_args]
results = {}
for mode in (('mxfp8',) if mxfp8_only == '1' else ('bf16', 'mxfp8')):
    path = Path(directory) / f'{mode}_node0_{ts}.log'
    rows, batch = {}, None
    with path.open() as stream:
        for line in stream:
            case = re.search(r'\btokens=\s*(\d+)', line)
            if case:
                batch = int(case[1])
            stats = re.search(r'\brank mean=([\d.]+) us range=([\d.]+) us', line)
            if stats:
                if batch is None or batch in rows:
                    raise ValueError(f'Unexpected result in {path}: {line.strip()}')
                mean, spread = map(float, stats.groups())
                if not (math.isfinite(mean) and mean > 0 and math.isfinite(spread) and spread >= 0):
                    raise ValueError(f'Invalid durations in {path}')
                rows[batch] = mean, spread
                batch = None
    if set(rows) != set(batches):
        raise ValueError(f'{path}: expected batches {batches}, found {sorted(rows)}')
    results[mode] = rows

if mxfp8_only == '1':
    print('BS    MXFP8 mean/us   range/us')
    for bs in batches:
        m, mr = results['mxfp8'][bs]
        print(f'{bs:4d} {m:13.3f} {mr:10.3f}')
    sys.exit(0)
print('BS    BF16 mean/us   range/us    MXFP8 mean/us   range/us    mean speedup')
for bs in batches:
    b, br = results['bf16'][bs]
    m, mr = results['mxfp8'][bs]
    print(f'{bs:4d} {b:14.3f} {br:10.3f} {m:16.3f} {mr:10.3f} {b/m:14.3f}x')
PY
}

compare_quant() {
    local run_dir launcher="$repo/scripts/run_ep64_fp8_combine.sh"
    if (( base_port >= 65535 )); then
        echo 'The grouped and staged runs require two consecutive ports' >&2
        return 2
    fi
    mkdir -p "$logs"
    run_dir="$(cd "$logs" && pwd)/quant_$(date +%Y%m%d_%H%M%S_%N)"
    mkdir "$run_dir"
    echo "EP64 quant comparison: $run_dir (workers=$worker_runtime, BS=$BS_LIST, timer=$timer)"
    if ! LOG_DIR="$run_dir/grouped" BASE_PORT="$base_port" SKIP_BUILD="$skip_build" \
        CHECK_STAGED_QUANT=1 DG_LL_COMBINE_STAGED_QUANT=0 bash "$launcher"; then
        local diagnostic
        diagnostic=$(find "$run_dir/grouped" -name '*_quant_failure.txt' -type f -print -quit)
        if [[ -n $diagnostic ]]; then
            cp "$diagnostic" "$run_dir/quant-failure.txt"
            cat "$run_dir/quant-failure.txt"
            echo "Validation report: $run_dir/quant-failure.txt"
        fi
        return 1
    fi
    sleep 5
    LOG_DIR="$run_dir/staged" BASE_PORT="$((base_port + 1))" SKIP_BUILD=1 \
        CHECK_STAGED_QUANT=0 DG_LL_COMBINE_STAGED_QUANT=1 bash "$launcher"
    run_on_node 0 --quant-report "$run_dir" > "$run_dir/quant-ep64.txt.tmp"
    mv "$run_dir/quant-ep64.txt.tmp" "$run_dir/quant-ep64.txt"
    cat "$run_dir/quant-ep64.txt"
    echo "Report: $run_dir/quant-ep64.txt"
}

[[ $worker_runtime == container || $worker_runtime == host ]] || { echo 'WORKER_RUNTIME must be container or host' >&2; exit 2; }
[[ $skip_build =~ ^[01]$ && $send_ab =~ ^[01]$ && $timer =~ ^[01]$ && $sync =~ ^[01]$ && $optimized_send =~ ^[01]$ ]] || {
    echo 'SKIP_BUILD, SEND_AB, ENABLE_TIMER, PROFILE_SYNC and DG_LL_COMBINE_OPTIMIZED_SEND must be 0 or 1' >&2; exit 2;
}
if [[ $send_ab == 1 && ( ${batches[*]} != 256 || $routing != balanced || $timer != 1 ) ]]; then
    echo 'SEND_AB=1 requires BS_LIST=256, ROUTING=balanced and ENABLE_TIMER=1 (defaults in SEND_AB mode)' >&2
    exit 2
fi
[[ $staged =~ ^[01]$ && $check_staged =~ ^[01]$ && $mxfp8_only =~ ^[01]$ ]] || { echo 'Invalid staged-quant option' >&2; exit 2; }
if [[ $staged == 1 || $check_staged == 1 ]]; then
    [[ $send_ab == 0 && $optimized_send == 1 ]] || { echo 'Use the real grouped sender for staged quant' >&2; exit 2; }
fi
[[ $base_port =~ ^[1-9][0-9]{0,4}$ && $((base_port + num_variants - 1)) -le 65535 ]] || {
    echo "BASE_PORT must leave $num_variants consecutive port(s) available" >&2; exit 2;
}
case ${1:-} in
    --quant-ab) compare_quant; exit ;;
    --quant-report) "$python" "$repo/scripts/report_fused_quant.py" "$2/grouped" "$2/staged"; exit ;;
    --build) prepare_extension; exit ;;
    --worker) worker "$2" "$3"; exit ;;
    --summary) summarize "$2"; exit ;;
    '') ;;
    *) echo "Usage: bash $0 [--quant-ab]" >&2; exit 2 ;;
esac
ts=$(date +%Y%m%d_%H%M%S_%N)
mkdir -p "$logs"
mkdir "$logs/$ts"
echo "EP64 logs: $logs/$ts (DG_LL_COMBINE_OPTIMIZED_SEND=$optimized_send)"
run_on_node 0 --build 2>&1 | tee "$logs/$ts/build_node0_$ts.log"
pids=()
for node in "${!nodes[@]}"; do
    if [[ $node == 0 ]]; then
        run_on_node "$node" --worker "$node" "$ts" &
    else
        run_on_node "$node" --worker "$node" "$ts" > "$logs/$ts/worker_node${node}_$ts.log" 2>&1 &
    fi
    pids+=("$!")
done
failed=0
for node in "${!pids[@]}"; do
    if ! wait "${pids[node]}"; then
        echo "Worker node$node (${nodes[node]}) failed; see $logs/$ts" >&2
        failed=1
    fi
done
(( failed == 0 )) || exit 1
run_on_node 0 --summary "$ts" | tee "$logs/$ts/summary_node0_$ts.log"
