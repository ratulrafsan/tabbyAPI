#!/usr/bin/env bash
# Launch tabbyAPI tuned for Inkling-2-Mini (looped transformer, EXL3 6 bpw) on 4090 + 3090.
# Needs patches/exl3_inkling2_loop.patch applied to the installed exllamav3 and the source-built
# extension in exl3_build/. Every weight sits in VRAM: none of the Q38 expert-split settings apply.
#
# Presets (environment variables):
#   DRAFT=1     DSpark drafter (MTP head) on the 3090: config_inkling2_dspark.yml
#               (code ~140 T/s, prose ~93, essay ~82 vs 88.7 plain; slower after very long prompts)
#   SRC=1       source checkpoint (NVFP4/MXFP8 packed, slow per-expert path): config_inkling2_src.yml
#   WARMUP=1    once the model is up, send short requests so the decode CUDA graphs
#               (widths 1/2/4/8) are captured before the first real request
# Extra arguments are passed through to main.py (e.g. --config config_inkling2_b45.yml); an
# explicit --config wins over DRAFT/SRC.

set -euo pipefail
cd "$(dirname "$0")"

EXL3_PKG=venv/lib/python3.13/site-packages/exllamav3
EXT_SO=exl3_build/lib/exllamav3_ext.cpython-313-x86_64-linux-gnu.so

# --- Checks -------------------------------------------------------------------------------------

# exllamav3 1.6.8+ has an Inkling 2 implementation of its own (inkling2_loop.py exists in a stock wheel
# too): the port's DSpark file tells the two apart. Without the patch the stock implementation loads the
# same model, slower (~64 T/s against 88.7) and without the settings below.
if [[ ! -f $EXL3_PKG/architecture/inkling2_dspark.py ]]; then
    echo "exllamav3 lacks the Inkling-2 patch (the fork's port). Apply it with:" >&2
    echo "  patch -d venv/lib/python3.13/site-packages -p1 < patches/exl3_inkling2_loop.patch" >&2
    exit 1
fi

# The decode kernels (conv step, attn_res, gates, attention) and the prefill attention products live
# in the patched extension. The wheel in the venv lacks them (from 1.6.8 it does have the expert
# kernels' activation); without them the decode step and the prefill attention run in PyTorch.
# Build: cd exllmv3 && ../venv/bin/python setup.py build_ext --build-lib ../exl3_build/lib \
#        --build-temp ../exl3_build/tmp        (~45 s for inkling2.cu alone, ~5 min full)
if [[ -f $EXT_SO && "${EXL3_I2_WHEEL_EXT:-0}" != "1" ]]; then
    export PYTHONPATH="$PWD/exl3_build/lib${PYTHONPATH:+:$PYTHONPATH}"
    STALE=$(find exllmv3/exllamav3/exllamav3_ext -type f -newer "$EXT_SO" 2>/dev/null | head -3)
    if [[ -n "$STALE" ]]; then
        echo "WARNING: extension sources are newer than $EXT_SO (rebuild it):" >&2
        echo "$STALE" | sed 's/^/           /' >&2
    fi
else
    echo "WARNING: running without the source-built extension: slow per-expert path" >&2
fi

# --- Config selection ---------------------------------------------------------------------------

HAS_CONFIG=0
for a in "$@"; do [[ $a == --config || $a == --config=* ]] && HAS_CONFIG=1; done
if [[ $HAS_CONFIG == 0 ]]; then
    if [[ "${SRC:-0}" == "1" ]]; then
        CONFIG=config_inkling2_src.yml
    elif [[ "${DRAFT:-0}" == "1" ]]; then
        CONFIG=config_inkling2_dspark.yml
    else
        CONFIG=config_inkling2.yml
    fi
    set -- --config "$CONFIG" "$@"
fi
# Note: --config drops other CLI overrides, and blank keys in the file inherit from config.yml
# (cache_size, cpu_moe_split_experts...): keep the Inkling configs fully specified.

CONFIG_FILE=""
for ((i = 1; i <= $#; i++)); do
    if [[ ${!i} == --config ]]; then j=$((i + 1)); CONFIG_FILE=${!j}; fi
    if [[ ${!i} == --config=* ]]; then CONFIG_FILE=${!i#--config=}; fi
done
# CUDA graph capture needs PyTorch's native allocator: with cuda_malloc_async the server dies
# on the first graph replay
if [[ -n "$CONFIG_FILE" ]] && ! grep -qE '^\s*cuda_malloc_async:\s*false' "$CONFIG_FILE"; then
    echo "WARNING: $CONFIG_FILE does not set 'cuda_malloc_async: false'; graph decode needs it" >&2
fi

# --- Environment --------------------------------------------------------------------------------

# GPU order: PyTorch's default (fastest first), cuda:0 = 4090, cuda:1 = 3090. The configs'
# autosplit_reserve [2560, 1024] and draft_gpu_split [0, 8] assume this order. The Q38 script's
# PCI_BUS_ID order would put the loop on the 3090.
unset CUDA_DEVICE_ORDER

# The generic control-vector hook would also steer the DSpark drafter's layers; Inkling uses
# EXL3_I2_CVEC instead (see below)
if [[ -n "${EXL3_CVEC:-}" ]]; then
    echo "NOTE: ignoring EXL3_CVEC (use EXL3_I2_CVEC for Inkling-2)" >&2
    unset EXL3_CVEC
fi

# Decode as CUDA graph replays (one graph per pass width; the loop must sit on one GPU, which
# the configs' reserve ensures). 0 runs every step op by op (~61 ms/token instead of ~11).
export EXL3_I2_GRAPH="${EXL3_I2_GRAPH:-1}"
# Widest multi-token graph (drafter verification passes are padded to 1/2/4/8)
export EXL3_I2_GRAPH_WIDTH="${EXL3_I2_GRAPH_WIDTH:-8}"
# Fused decode kernels (norm, residual, gates, sinks): 1,987 -> 1,169 launches per token
export EXL3_I2_FUSE="${EXL3_I2_FUSE:-1}"
# Prefill attention through the extension's cuBLAS products (161K prompt: 883 s -> 140 s)
export EXL3_I2_PREFILL_KERNEL="${EXL3_I2_PREFILL_KERNEL:-1}"
# Input embedding table in system RAM, so layers 6-17 (the loop) fit the 4090 with the full
# cache. "gpu" puts it back in VRAM and splits the loop across GPUs (+0.9 ms/token)
export EXL3_I2_EMBED="${EXL3_I2_EMBED:-cpu}"
# Vision tower (fp32, ~1.2 GiB) on the last GPU = the 3090
export EXL3_I2_VISION_DEVICE="${EXL3_I2_VISION_DEVICE:-last}"
# Activation dtype inside the model: fp16 (default), bf16 (as the transformers reference), fp32
export EXL3_I2_ADT="${EXL3_I2_ADT:-fp16}"
# Pipelined prefill (both GPUs under full load at once) power-cycled this PC 3/3 times: keep off
if [[ "${EXL3_I2_PIPELINED_PREFILL:-0}" == "1" ]]; then
    echo "WARNING: EXL3_I2_PIPELINED_PREFILL=1 has power-cycled this machine before" >&2
fi
export EXL3_I2_PIPELINED_PREFILL="${EXL3_I2_PIPELINED_PREFILL:-0}"
export EXL3_PIPELINED_PREFILL=0

# Optional, off unless set in the environment of this script (exllmv3 README, "LoopCD" and
# "Control vector for Inkling-2"):
#   EXL3_I2_LOOPCD=hidden|logits  [EXL3_I2_LOOPCD_REF=1] [EXL3_I2_LOOPCD_W=0.3] [EXL3_I2_LOOPCD_WMAX=0.5]
#       LoopCD decoding. logits: -13% decode, -18% prefill, +0.7 GiB on the 3090; hidden: no cost.
#       No measurable quality gain in the tests of 2026-11-25
#   EXL3_I2_CVEC=$PWD/cvec/inkling2_glp48.safetensors  [EXL3_I2_CVEC_SCALE=0.25]
#       control vector with one direction per layer application (-3% decode)
#   EXL3_I2_STATS=200   print graph vs op-by-op forward counts every 200 forwards
# Debug / test switches that cost speed or change results: say so when one is set
for v in EXL3_I2_LOOPCD EXL3_I2_CVEC EXL3_I2_STATS EXL3_I2_NAN_CHECK EXL3_I2_CONV_FP32 \
         EXL3_I2_PASSES EXL3_I2_DSPARK_WINDOW EXL3_I2_KERNELS EXL3_I2_MOE EXL3_I2_ATTN_KERNEL \
         EXL3_I2_QKV_KERNEL CUDA_LAUNCH_BLOCKING; do
    [[ -n "${!v:-}" ]] && echo "NOTE: $v=${!v} is set" >&2
done

echo "Inkling-2: $* | graph=$EXL3_I2_GRAPH width=$EXL3_I2_GRAPH_WIDTH fuse=$EXL3_I2_FUSE" \
     "prefill_kernel=$EXL3_I2_PREFILL_KERNEL embed=$EXL3_I2_EMBED adt=$EXL3_I2_ADT" >&2

# --- Launch -------------------------------------------------------------------------------------

if [[ "${WARMUP:-0}" == "0" ]]; then
    exec venv/bin/python main.py "$@"
fi

venv/bin/python main.py "$@" &
SERVER_PID=$!
trap 'kill -INT "$SERVER_PID" 2>/dev/null' INT TERM

URL="${WARMUP_URL:-http://127.0.0.1:5000}"
(
    until curl -sf "$URL/v1/models" >/dev/null 2>&1; do
        kill -0 "$SERVER_PID" 2>/dev/null || exit 0
        sleep 2
    done
    # A few short greedy replies: captures the width-1 graph, and with DRAFT=1 the verification
    # widths; repeated text makes the drafter's longer passes happen too
    for p in "Count from 1 to 40, separated by commas." \
             "Write a Python function that returns the n-th Fibonacci number."; do
        curl -sf "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
            -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":160,\"temperature\":0}" \
            >/dev/null 2>&1 || true
    done
    echo "Inkling-2 warm-up done" >&2
) &
WARMUP_PID=$!

set +e
wait "$SERVER_PID"
STATUS=$?
kill "$WARMUP_PID" 2>/dev/null
exit $STATUS
