#!/bin/bash
# Update tabbyAPI + a local exllamav3 checkout, then install the NEWEST
# exllamav3 into the venv — without the stock updater downgrading it.
#
# WHAT THE NATIVE UPDATER DOES DIFFERENTLY (and why this script exists):
#   TabbyAPI's stock update path (update_scripts/update_deps.sh, i.e.
#   `start.py --update-deps`) installs the pyproject.toml dependency set,
#   which HARD-PINS exllamav3 to one specific prebuilt wheel URL (a fixed
#   release, e.g. v1.4.5). So every stock update silently DOWNGRADES the
#   venv's exllamav3 back to that pin — even if you just updated your
#   exllamav3 checkout to a newer version, because the venv never points
#   at the checkout. Updating the checkout alone does nothing.
#
#   This script reverses the order of operations:
#     1. git pull BOTH repos (tabbyAPI + exllamav3 checkout). Tracked local
#        edits in tabbyAPI are auto-stashed and popped after the pull.
#     2. Run the stock dep update with `--nowheel`, which skips the pinned
#        wheel deps (exllamav3, torch) and updates everything else normally.
#     3. Install exllamav3 LAST, from the checkout's matching release wheel
#        (URL built from the checkout tag + installed Python/torch/CUDA),
#        so nothing can overwrite it afterwards. Falls back to building
#        from the checkout when no matching wheel exists (--build forces it).
#   Net effect: the venv ends up with the checkout's version, not the pin.
#
# PREREQUISITES (Linux, NVIDIA/CUDA):
#   - Run from a copy of this file placed in <tabbyAPI>/update_scripts/
#     (it locates the repo root from its own path; venv at <tabbyAPI>/venv).
#   - A git checkout of https://github.com/turboderp-org/exllamav3
#     at ~/LLM/exllamav3, or set EXL3_DIR=/path/to/checkout.
#   - Source-build fallback needs cmake/ninja present in the venv
#     (they usually already are in TabbyAPI's venv).
#
# Usage: ./update_scripts/update_exl3.sh [--build]
#   --build           skip the release-wheel shortcut, always compile from the checkout
#   EXL3_DIR=<path>   location of the exllamav3 git checkout (default ~/LLM/exllamav3)
#   CU_FLAVOR=cu128|cu132   override the wheel CUDA flavor (default: auto-detect)

set -euo pipefail

TABBY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
EXL3_DIR="${EXL3_DIR:-$HOME/llm/exllamav3}"
VENV="$TABBY_DIR/venv"
FORCE_BUILD=0
[[ "${1:-}" == "--build" ]] && FORCE_BUILD=1

cd "$TABBY_DIR"
source "$VENV/bin/activate"
echo "==> venv: $VENV"

# --- 1. Update repos -------------------------------------------------------
if git -C "$EXL3_DIR" rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1; then
    echo "==> Pulling exllamav3 checkout ($EXL3_DIR)"
    git -C "$EXL3_DIR" pull --ff-only
else
    # A local branch with no upstream (local-patches: the local patches rebased onto a release
    # tag, see Q38_FLASH_NEXT_TUNING.md). Rebasing is done by hand first; here only fetch, and
    # the install below uses the branch's base tag
    echo "==> exllamav3 checkout on local branch $(git -C "$EXL3_DIR" branch --show-current): fetching only"
    git -C "$EXL3_DIR" fetch origin --tags
fi
EXL3_TAG="$(git -C "$EXL3_DIR" describe --tags --abbrev=0)"
EXL3_SHA="$(git -C "$EXL3_DIR" rev-parse --short HEAD)"
echo "    exllamav3 at $EXL3_TAG ($EXL3_SHA)"

echo "==> Pulling tabbyAPI"
# Stash tracked local edits (e.g. sampler_overrides/) — upstream often touches
# the same files, which would abort the pull. Restored after; conflicts keep
# the stash entry so nothing is lost.
STASHED=0
if ! git diff --quiet; then
    git stash push -m "update_exl3.sh auto-stash"
    STASHED=1
fi
if git rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1; then
    git pull --ff-only
else
    # A local branch with no upstream (local-patches: the local commits on top of upstream main, published
    # on the fork; see Q38_FLASH_NEXT_TUNING.md). Only fetch here; rebase by hand: git rebase origin/main
    echo "    tabbyAPI on local branch $(git branch --show-current): fetching only"
    git fetch origin
    echo "    $(git rev-list --count HEAD..origin/main) upstream commits not in this branch (git rebase origin/main)"
fi
if [[ $STASHED -eq 1 ]]; then
    if ! git stash pop; then
        echo "!! WARNING: stash pop conflicted (upstream changed your edited files)."
        echo "   Your local edits are safe in 'git stash list'. Resolve manually."
    fi
fi

# --- 2. Update tabbyAPI deps WITHOUT touching the pinned exllamav3 wheel ---
# --nowheel = skip wheel deps (exllamav3, torch); everything else updates normally.
echo "==> Updating tabbyAPI dependencies (--update-deps --nowheel)"
python3 start.py --update-deps --nowheel

# --- 3. Install newest exllamav3 (LAST, so nothing can overwrite it) -------
PYTAG="cp$(python3 -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"
# torch tag = installed torch version, normalized to 3 parts (2.11.0+cu130 -> 2.11.0)
TORCH_TAG="torch$(python3 -c 'import torch; v=torch.__version__.split("+")[0].split("."); print(".".join((v+["0"])[:3]))')"
# Wheel FLAVOR derived from the installed torch's CUDA series (upstream releases
# ship cu128/cu132 flavors). Override if needed: CU_FLAVOR=cu128 or CU_FLAVOR=cu132
CU_TAG="${CU_FLAVOR:-cu$(python3 -c 'import torch; c=torch.version.cuda or "12.8"; print("132" if c.startswith("13") else "128")')}"
WHEEL="exllamav3-${EXL3_TAG#v}+${CU_TAG}.${TORCH_TAG}-${PYTAG}-${PYTAG}-linux_x86_64.whl"
WHEEL_URL="https://github.com/turboderp-org/exllamav3/releases/download/${EXL3_TAG}/${WHEEL}"

if [[ $FORCE_BUILD -eq 0 ]] && curl -fsIL "$WHEEL_URL" -o /dev/null; then
    echo "==> Installing prebuilt release wheel: $WHEEL"
    pip install --force-reinstall --no-deps "$WHEEL_URL"
else
    echo "==> No matching release wheel ($WHEEL) — building from checkout"
    pip install --force-reinstall --no-deps --no-build-isolation "$EXL3_DIR"
fi

# --- 4. Verify --------------------------------------------------------------
echo "==> Installed exllamav3:"
pip show exllamav3 | grep -E "^(Name|Version|Location)"
python3 -c "import exllamav3; print('import OK from', exllamav3.__file__)"
echo "==> Done. Restart TabbyAPI to pick it up; the log should show the version above."
