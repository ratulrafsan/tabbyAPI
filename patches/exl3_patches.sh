#!/usr/bin/env bash
# Manage the local exllamav3 patches in the venv's installed package.
#
#   patches/exl3_patches.sh status   show which patches are applied
#   patches/exl3_patches.sh apply    apply any missing patches (in order)
#   patches/exl3_patches.sh revert   remove applied patches (reverse order)
#   patches/exl3_patches.sh export   regenerate the patch files from the exllamav3 checkout's
#                                    local-patches branch (EXL3_DIR, default exllmv3)
#
# Each step is dry-run first, so a patch that no longer fits a newer exllamav3 is reported
# and nothing is half-applied.

set -euo pipefail
cd "$(dirname "$0")/.."

SITE="venv/lib/python3.13/site-packages"
# v1.6.9: exl3_moe_cpu_split_draft.patch is gone: upstream keeps a draft model or MTP head on the GPU unless it gets
# its own split. It is kept in patches/v1.6.7/, and the branch it comes from is local-patches-v1.6.7
PATCHES=(exl3_moe_split_placement.patch exl3_prefill_pipeline.patch exl3_control_vector.patch exl3_pipelined_prefill_cpu_moe.patch exl3_promote_late.patch exl3_expert_lookahead.patch exl3_inkling2_loop.patch exl3_sensenova_loop.patch)   # apply order
# Patches made of several commits: the subject prefix of their first commit. Such a patch runs from that commit to
# the one before the next marked patch (or to the branch tip); the patch before it ends just below that commit.
declare -A FIRST_SUBJECT=([exl3_sensenova_loop.patch]="Local: SenseNova Loop:")

is_applied() { patch --dry-run -R -s -f -d "$SITE" -p1 < "patches/$1" >/dev/null 2>&1; }
can_apply()  { patch --dry-run -s -f -d "$SITE" -p1 < "patches/$1" >/dev/null 2>&1; }

version=$(venv/bin/pip show exllamav3 2>/dev/null | awk '/^Version:/{print $2}')
echo "exllamav3 ${version:-not installed} in $SITE"

case "${1:-status}" in
    status)
        for p in "${PATCHES[@]}"; do
            if is_applied "$p"; then echo "  applied      $p"
            elif can_apply "$p"; then echo "  not applied  $p"
            else echo "  CONFLICT     $p (doesn't fit this exllamav3 version)"
            fi
        done
        ;;
    apply)
        for p in "${PATCHES[@]}"; do
            if is_applied "$p"; then
                echo "  already applied  $p"
            elif can_apply "$p"; then
                patch -s -d "$SITE" -p1 < "patches/$p"
                echo "  applied          $p"
            else
                echo "  FAILED           $p: doesn't fit this exllamav3 version; needs re-porting" >&2
                exit 1
            fi
        done
        ;;
    revert)
        for ((i = ${#PATCHES[@]} - 1; i >= 0; i--)); do
            p="${PATCHES[$i]}"
            if is_applied "$p"; then
                patch -s -R -d "$SITE" -p1 < "patches/$p"
                echo "  reverted         $p"
            else
                echo "  not applied      $p"
            fi
        done
        ;;
    export)
        # Regenerate the patch files from the local-patches branch of the exllamav3 checkout
        # (one commit per patch, in PATCHES order, on top of a release tag), e.g. after rebasing
        # it onto a new release
        EXL3_DIR="${EXL3_DIR:-exllmv3}"
        base=$(git -C "$EXL3_DIR" describe --tags --abbrev=0 local-patches)
        mapfile -t commits < <(git -C "$EXL3_DIR" rev-list --reverse "$base"..local-patches)
        if [[ ${#commits[@]} -lt ${#PATCHES[@]} ]]; then
            echo "  expected at least ${#PATCHES[@]} commits on local-patches above $base, found ${#commits[@]}" >&2
            exit 1
        fi
        # Patches without a marker are one commit each, in order; the last unmarked patch also takes the commits that
        # follow its own up to the first marked patch (work added after the branch was pushed is not amended in)
        starts=()
        for i in "${!PATCHES[@]}"; do
            subj="${FIRST_SUBJECT[${PATCHES[$i]}]:-}"
            if [[ -n "$subj" ]]; then
                c=""
                for k in "${commits[@]}"; do
                    if [[ "$(git -C "$EXL3_DIR" log -1 --format=%s "$k")" == "$subj"* ]]; then c="$k"; break; fi
                done
                if [[ -z "$c" ]]; then echo "  no commit starting with '$subj' for ${PATCHES[$i]}" >&2; exit 1; fi
                starts+=("$c")
            else
                starts+=("${commits[$i]}")
            fi
        done
        last=$(( ${#PATCHES[@]} - 1 ))
        for i in "${!PATCHES[@]}"; do
            from="${starts[$i]}"
            next="${PATCHES[$((i + 1))]:-}"
            if [[ $i -eq $last ]]; then
                to="local-patches"
            elif [[ -n "${FIRST_SUBJECT[$next]:-}" ]]; then
                to="${starts[$((i + 1))]}^"
            else
                to="$from"
            fi
            n=$(git -C "$EXL3_DIR" rev-list --count "$from^..$to")
            extra=""
            [[ $n -gt 1 ]] && extra=" + $(( n - 1 )) more"
            git -C "$EXL3_DIR" diff "$from^" "$to" -- exllamav3 > "patches/${PATCHES[$i]}"
            echo "  exported         ${PATCHES[$i]}  ($(git -C "$EXL3_DIR" log -1 --format=%s "$from")$extra)"
        done
        echo "  base: $base"
        ;;
    *)
        echo "usage: $0 {status|apply|revert|export}" >&2
        exit 2
        ;;
esac
