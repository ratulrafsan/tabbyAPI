#!/usr/bin/env bash
# Launch tabbyAPI for SenseNova-Loop-9B (looped Qwen3.5-style hybrid, EXL3) on the 4090.
# Needs patches/exl3_sensenova_loop.patch applied to the installed exllamav3 (upstream PR #609).
# The whole model and its cache fit the first GPU; nothing here uses the Q38 expert-split settings.
#
# Presets (environment variable DRAFT):
#   DRAFT=dflash (default)  DFlash2 draft model: code ~200 T/s, math ~230, list ~118, prose ~74 (plain: 61)
#   DRAFT=mtp               MTP head: code ~157, math ~148, list ~120, prose ~94; better for prose-heavy use
#
# Context presets (environment variable CTX; FP16 cache, measured 2026-11-26 with DFlash2):
#   CTX=200k (default)  204,800 tokens, everything on the 4090 (22.8 GiB peak). Full speed.
#   CTX=287k            286,720 tokens: target on the 4090 (23.7 GiB peak), draft model on the 3090,
#                       vision tower in system RAM. Decode -4%, prefill -5%, images slower.
#   CTX=512k            524,288 tokens (the model's maximum): target layers split over both GPUs.
#                       Decode -7%, prefill -42% (the 4090's x4 link). 23.9 + 18.0 GiB.
# Sampling defaults: temperature 1.0, top-p 0.95 (sampler_overrides/sensenova_loop.yml).
# Extra arguments are passed through to main.py; an explicit --config wins over DRAFT and CTX.

set -euo pipefail
cd "$(dirname "$0")"

EXL3_PKG=venv/lib/python3.13/site-packages/exllamav3
if [[ ! -f $EXL3_PKG/architecture/sensenova_loop.py ]]; then
    echo "exllamav3 lacks the SenseNova Loop patch. Apply it with:" >&2
    echo "  patches/exl3_patches.sh apply" >&2
    exit 1
fi

HAS_CONFIG=0
for a in "$@"; do [[ $a == --config || $a == --config=* ]] && HAS_CONFIG=1; done
if [[ $HAS_CONFIG == 0 ]]; then
    if [[ "${DRAFT:-dflash}" == "mtp" ]]; then
        CONFIG=config_sensenova_loop.yml            # the model's own MTP head
    else
        CONFIG=config_sensenova_loop_dflash.yml     # the official DFlash2 draft model (BF16, +2.4 GiB)
    fi
    # The larger contexts are the same config with the context and the placement rewritten
    RUN=config_sensenova_loop.run.yml
    case "${CTX:-200k}" in
        200k) RUN=$CONFIG ;;
        287k) sed -e 's/^  max_seq_len: .*/  max_seq_len: 286720/' -e 's/^  cache_size: .*/  cache_size: 286720/' \
                  -e 's/^  vision_offload: .*/  vision_offload: true/' \
                  -e 's/^  draft_gpu_split: .*/  draft_gpu_split: [0, 8]/' "$CONFIG" > $RUN
              [[ "${DRAFT:-dflash}" == "mtp" ]] && \
                  echo "NOTE: CTX=287k is sized for DRAFT=dflash; with the MTP head some target layers may land on the 3090" >&2 ;;
        512k) sed -e 's/^  max_seq_len: .*/  max_seq_len: 524288/' -e 's/^  cache_size: .*/  cache_size: 524288/' \
                  -e 's/^  vision_offload: .*/  vision_offload: true/' \
                  -e 's/^  draft_gpu_split: .*/  draft_gpu_split: [0, 8]/' \
                  -e 's/^  autosplit_reserve: .*/  autosplit_reserve: [512, 0]/' "$CONFIG" > $RUN ;;
        *) echo "CTX must be 200k, 287k or 512k" >&2; exit 2 ;;
    esac
    set -- --config "$RUN" "$@"
fi

# GPU order: PyTorch's default (fastest first), cuda:0 = 4090
unset CUDA_DEVICE_ORDER
unset EXL3_CVEC
# Pipelined prefill (both GPUs under full load at once) has power-cycled this PC: keep it off
export EXL3_PIPELINED_PREFILL=0
# Fused Triton router kernel (0 = plain torch router, about 8x slower decoding)
export EXL3_LOOP_ROUTER_TRITON="${EXL3_LOOP_ROUTER_TRITON:-1}"

exec venv/bin/python main.py "$@"
