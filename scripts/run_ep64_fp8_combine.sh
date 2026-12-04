#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-deepep_test}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann-9.3.0.P257/set_env.sh}"
PY_BIN="${PY_BIN:-/usr/local/python3.12.13/bin/python}"
LOG_DIR="${LOG_DIR:-${REPO_DIR}/ep64_logs}"

NODES=(
    141.61.54.180
    141.61.54.176
    141.61.54.172
    141.61.54.168
    141.61.54.220
    141.61.54.216
    141.61.54.212
    141.61.54.208
)
MASTER_ADDR="${NODES[0]}"
BASE_PORT="${BASE_PORT:-29600}"

HIDDEN="${HIDDEN:-5120}"
INTERMEDIATE="${INTERMEDIATE:-2304}"
NUM_EXPERTS="${NUM_EXPERTS:-384}"
NUM_TOPK="${NUM_TOPK:-6}"
NUM_SHARED="${NUM_SHARED:-1}"
BS_LIST="${BS_LIST:-1 16 32 64 128 256 1024}"
ROUTING="${ROUTING:-uniform}"              # uniform | skew
DG_HCCL_LAYER="${DG_HCCL_LAYER:-hybrid}"

# ================== Single-node Worker ==================
if [ "${1:-}" = "--worker" ]; then
    NODE_RANK="$2"
    RUN_TS="$3"

    source "${CANN_ENV}"
    export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
    export PATH="/usr/local/python3.12.13/bin:${PATH}"
    export DG_JIT_CACHE_DIR="/tmp/dg_jit_cache_ep64"
    mkdir -p "${DG_JIT_CACHE_DIR}" "${LOG_DIR}"

    if [ -f /usr/include/c++/12/bits/stl_pair.h ]; then
        mkdir -p /tmp/dg_stdlib_shim/bits
        if [ ! -f /tmp/dg_stdlib_shim/bits/stl_pair.h ]; then
            cp /usr/include/c++/12/bits/stl_pair.h /tmp/dg_stdlib_shim/bits/stl_pair.h
            sed -i 's/pair& operator=(const pair&) = delete;/\/\/ patched for bisheng c++20/' /tmp/dg_stdlib_shim/bits/stl_pair.h
        fi
        export CPLUS_INCLUDE_PATH="/tmp/dg_stdlib_shim:${CPLUS_INCLUDE_PATH:-}"
    fi

    export MASTER_ADDR="${MASTER_ADDR}"
    export WORLD_SIZE="${#NODES[@]}"
    export RANK="${NODE_RANK}"
    export DG_HCCL_LAYER="${DG_HCCL_LAYER}"
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_CONNECT_TIMEOUT=1200

    cd "${REPO_DIR}"

    run_one_mode() {
        local mode="$1"
        local tag="$2"
        local port="$3"
        local logfile="${LOG_DIR}/ep64_${tag}_${ROUTING}_node${NODE_RANK}_${RUN_TS}.log"

        export MASTER_PORT="${port}"
        export DG_LL_FP8_COMBINE="${mode}"

        if [ "${NODE_RANK}" = "0" ]; then
            echo "=== [EP64 ${tag}] DG_LL_FP8_COMBINE=${mode} | routing=${ROUTING} | BS=${BS_LIST} ==="
            "${PY_BIN}" tests/test_mega_moe.py \
                --num-processes 8 \
                --hidden ${HIDDEN} \
                --intermediate-hidden ${INTERMEDIATE} \
                --num-experts ${NUM_EXPERTS} \
                --num-topk ${NUM_TOPK} \
                --num-shared-experts ${NUM_SHARED} \
                --num-tokens ${BS_LIST} \
                --low-latency 1 \
                --routing "${ROUTING}" \
                --skip-baseline 2>&1 | tee "${logfile}"
        else
            "${PY_BIN}" tests/test_mega_moe.py \
                --num-processes 8 \
                --hidden ${HIDDEN} \
                --intermediate-hidden ${INTERMEDIATE} \
                --num-experts ${NUM_EXPERTS} \
                --num-topk ${NUM_TOPK} \
                --num-shared-experts ${NUM_SHARED} \
                --num-tokens ${BS_LIST} \
                --low-latency 1 \
                --routing "${ROUTING}" \
                --skip-baseline > "${logfile}" 2>&1
        fi
    }

    run_one_mode 0 "bf16" "${BASE_PORT}"
    sleep 5
    run_one_mode 1 "mxfp8" "$((BASE_PORT + 1))"
    exit 0
fi

# ================== Master Launcher (run on host, exec inside deepep_test) ==================
RUN_TS=$(date +%Y%m%d_%H%M%S)
mkdir -p "${LOG_DIR}"
echo "Launching EP64 BF16 vs MXFP8 (${#NODES[@]} nodes, container=${CONTAINER_NAME}, BS=${BS_LIST}, routing=${ROUTING})..."

PIDS=()
for i in "${!NODES[@]}"; do
    ip="${NODES[$i]}"
    inner_cmd="HIDDEN='${HIDDEN}' INTERMEDIATE='${INTERMEDIATE}' NUM_EXPERTS='${NUM_EXPERTS}' NUM_TOPK='${NUM_TOPK}' NUM_SHARED='${NUM_SHARED}' BS_LIST='${BS_LIST}' ROUTING='${ROUTING}' BASE_PORT='${BASE_PORT}' DG_HCCL_LAYER='${DG_HCCL_LAYER}' CANN_ENV='${CANN_ENV}' PY_BIN='${PY_BIN}' LOG_DIR='${LOG_DIR}' bash '${REPO_DIR}/scripts/run_ep64_fp8_combine.sh' --worker ${i} ${RUN_TS}"
    if [ -n "${CONTAINER_NAME}" ]; then
        remote_cmd="docker exec ${CONTAINER_NAME} bash -lc \"${inner_cmd}\""
    else
        remote_cmd="${inner_cmd}"
    fi
    ssh -o StrictHostKeyChecking=no "${ip}" "${remote_cmd}" &
    PIDS+=($!)
done

FAILED=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAILED=1
done

if [ "${FAILED}" -ne 0 ]; then
    echo "ERROR: some nodes failed, check ${LOG_DIR}/ep64_*_${RUN_TS}.log"
    exit 1
fi

# ================== Summary Table ==================
SUMMARY_PY="python3"
if [ -x "${PY_BIN}" ]; then
    SUMMARY_PY="${PY_BIN}"
fi
"${SUMMARY_PY}" - "${LOG_DIR}/ep64_bf16_${ROUTING}_node0_${RUN_TS}.log" "${LOG_DIR}/ep64_mxfp8_${ROUTING}_node0_${RUN_TS}.log" << 'PYEOF'
import re, sys

def parse(path):
    res = {}
    pat = re.compile(r"tokens=\s*(\d+)\s*\|\s*RMSNorm=\d+(?:\s*\|\s*routing=\w+)?\s*\|\s*([\d.]+)\s*us(?:\s*\(range\s*([\d.]+)\s*us\))?")
    with open(path) as f:
        for line in f:
            m = pat.search(line)
            if m:
                rng = float(m.group(3)) if m.group(3) is not None else None
                res[int(m.group(1))] = (float(m.group(2)), rng)
    return res

bf16 = parse(sys.argv[1])
mxfp8 = parse(sys.argv[2])

print("\n========================= EP64 BF16 vs MXFP8 Combine Summary =========================")
print(f"{'BS':>6} | {'BF16 (us)':>10} | {'BF16 Range':>10} | {'MXFP8 (us)':>10} | {'MXFP8 Range':>11} | {'Diff (us)':>10} | {'Speedup':>16}")
print("-" * 88)
for bs in sorted(set(bf16) | set(mxfp8)):
    b_val = bf16.get(bs)
    m_val = mxfp8.get(bs)
    if b_val is not None and m_val is not None:
        b, br = b_val
        m, mr = m_val
        diff = m - b
        pct = (b / m - 1.0) * 100.0
        br_s = f"{br:8.2f}us" if br is not None else "N/A"
        mr_s = f"{mr:9.2f}us" if mr is not None else "N/A"
        print(f"{bs:>6} | {b:>10.2f} | {br_s:>10} | {m:>10.2f} | {mr_s:>11} | {diff:>+10.2f} | {b/m:>6.3f}x ({pct:+.1f}%)")
    else:
        print(f"{bs:>6} | {str(b_val):>10} | {'N/A':>10} | {str(m_val):>10} | {'N/A':>11} | {'N/A':>10} | {'N/A':>16}")
print("======================================================================================\n")
PYEOF
