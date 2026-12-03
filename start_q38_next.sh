#!/usr/bin/env bash
# Launch tabbyAPI tuned for Qwen3.8 Flash Next 4.05bpw on 3090 (x16) + 4090 (x4).
# See Q38_FLASH_NEXT_TUNING.md for how these values were chosen.
# Extra arguments are passed through to main.py (e.g. --config other.yml).

set -euo pipefail
cd "$(dirname "$0")"

# GPU order: cuda:0 = 3090 (PCIe 4.0 x16), cuda:1 = 4090 (PCIe 3.0 x4)
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Asymmetric expert split: text layers 0-32 (on the 3090) keep cpu_moe_split_experts (350)
# experts each in system RAM. Layer 33 is also marked for splitting but doesn't fit on the
# 3090; autosplit reloads it on the 4090 unsplit. Layers 33-47 sit fully in VRAM on
# the 4090, so prefill never streams experts over x4.
# The MTP layer stays fully in VRAM (+~5% decode) and takes none of the split slots: exllamav3 1.6.8+
# splits a draft model or MTP head only when it is given a split of its own (before that this needed
# patches/v1.6.7/exl3_moe_cpu_split_draft.patch and EXL3_MOE_CPU_SPLIT_DRAFT=0).
export EXL3_MOE_CPU_SPLIT_LAYERS=34

# DMA streamed experts straight from the worker's arena (+~14% prompt processing)
export EXL3_MOE_PINNED_ARENA=1

# P-cores only; also covers the MTP layer's worker (config cpu_moe_threads covers the main one)
export EXL3_MOE_CPU_THREADS=8
# Pin the 8 workers one per physical core, P-cores first (LPs 0,2,...,14). exllamav3 1.6.0 turned
# pinning off by default on Linux; unpinned, the workers drift onto E-cores and decode drops from
# ~32 to ~19 T/s on this CPU. HOST_CORES=0: don't confine the host process to a reserved core
# (1.6.0's new default of 1 puts all of tabby on one E-core; no better, slightly slower prefill)
export EXL3_MOE_CPU_PIN=1
export EXL3_MOE_HOST_CORES=0

# Streaming / dynamic hot-expert placement
export EXL3_MOE_CPU_WSLOT_MB=96
export EXL3_MOE_STREAM_BATCH_EXPERTS=32
# The value the bandwidth probe picks for the x16 link (20.6 GB/s); setting it skips the probe
# (~0.5 s on the first long prompt after load; needs patches/exl3_prefill_pipeline.patch)
export EXL3_MOE_STREAM_T=9
# Prefill: fold a prompt's partial last page into the chunk before it instead of a separate
# forward (needs patches/exl3_prefill_pipeline.patch). Every chunk streams the experts once, so
# that pass cost as much as a full chunk: short prompts and follow-up turns ~45% faster. The
# next turn resumes from the previous chunk boundary instead of the last page. 0 restores it.
export EXL3_PREFILL_MERGE_LAST_PAGE=1
# Pipelined prefill (patches/exl3_pipelined_prefill_cpu_moe.patch, ported from auryn-macmillan's
# fork): the 3090 starts chunk N+1 while the 4090 finishes chunk N. ~10% faster prefill on prompts
# over one 4096-token chunk; single-chunk prompts and decode unchanged. The startup log says
# "Pipelined prefill: on, route cuda:0 -> cuda:1 -> cuda:0". 0 turns it off.
export EXL3_PIPELINED_PREFILL="${EXL3_PIPELINED_PREFILL:-1}"
# Promote-on-miss: allow one promotion per split layer per step instead of upstream's 6 in total.
# exllamav3 1.6.8+ runs the promotion bookkeeping after the pass is queued, hidden behind the GPU's
# work (what patches/v1.6.7/exl3_promote_late.patch and EXL3_MOE_CPU_PROMOTE_LATE=1 did before), so
# only the budget is set here. Measured 2026-11-23 on 1.6.7: 63.3 -> 74.7 T/s on the 8-request
# profile session, GPU hit rate 61% -> 76%. EXL3_MOE_CPU_PROMOTE_BUDGET=6 restores the stock value.
export EXL3_MOE_CPU_PROMOTE_BUDGET="${EXL3_MOE_CPU_PROMOTE_BUDGET:-33}"
export EXL3_MOE_CPU_SWAP_FLOOR=1
export EXL3_MOE_CPU_SWAP_INTERVAL=32
export EXL3_MOE_CPU_SWAP_MAX=256

if [[ $# -eq 0 ]]; then
    set -- --config config.yml
fi

# Saved expert placement (needs patches/exl3_moe_split_placement.patch):
#   PLACEMENT=<name>    start from placements/<name>.json if it exists, and save the
#                       placement learned during this session back to it on shutdown.
#                       Without PLACEMENT the model starts cold and nothing is saved.
#   PLACEMENT_SAVE=0    load the profile but don't overwrite it on shutdown
if [[ -n "${PLACEMENT:-}" ]]; then
    export EXL3_MOE_PLACEMENT_LOAD="$PWD/placements/${PLACEMENT}.json"
    if [[ "${PLACEMENT_SAVE:-1}" != "0" ]]; then
        export EXL3_MOE_PLACEMENT_SAVE="$EXL3_MOE_PLACEMENT_LOAD"
    fi
fi

# Generic expert-placement warm-up (warmup_q38_next.py): once the model is loaded, send
# mixed shader/Go/web/document/agent prompts so hot experts get promoted into VRAM.
#   WARMUP=1            run it (default off; a saved PLACEMENT profile is faster)
#   WARMUP_URL=...      server address (default http://127.0.0.1:5000)
#   WARMUP_ROUNDS=N     passes over the prompt set (default 2, ~28 requests, ~3 min)
if [[ "${WARMUP:-0}" == "0" ]]; then
    exec venv/bin/python "${Q38_MAIN:-main.py}" "$@"
fi

venv/bin/python "${Q38_MAIN:-main.py}" "$@" &
SERVER_PID=$!
trap 'kill -INT "$SERVER_PID" 2>/dev/null' INT TERM

venv/bin/python warmup_q38_next.py --url "${WARMUP_URL:-http://127.0.0.1:5000}" \
    --rounds "${WARMUP_ROUNDS:-2}" &
WARMUP_PID=$!

# Stop the warm-up if the server exits first; return the server's exit status
wait "$SERVER_PID"
STATUS=$?
kill "$WARMUP_PID" 2>/dev/null
wait "$SERVER_PID" 2>/dev/null
exit $STATUS
