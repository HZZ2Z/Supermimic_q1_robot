#!/usr/bin/env bash
# --check: under 1 minute on CPU, no training.
# --eval-only: a few minutes on CPU for the official 40 episodes.
# --full: about 105 minutes (90m25s GPU training, about 13m calibration/export,
# and the CPU evaluation). The exploratory Cal125-to-R89 DAG uses archived inputs.
set -euo pipefail

source "$(dirname "$0")/env.sh"
repo=$r90_repo
export Q1_PYTHON=${Q1_PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1
version="$repo/docs/versions/r90"
steps="$repo/scripts/r90/reproduce_steps.py"

usage() {
    printf 'Usage: %s --check | {--eval-only|--full} OFFICIAL_COURSE_REPO CLEAN_OUT_DIR\n' "$0" >&2
    exit 2
}

check_archive() {
    (cd "$repo" && sha256sum -c docs/versions/r90/submission/SHA256SUMS)
    "$Q1_PYTHON" "$repo/scripts/r90/verify_release.py"
    (cd "$repo" && "$Q1_PYTHON" scripts/r90/check_data.py)
}

case ${1:-} in
    --check)
        [[ $# == 1 ]] || usage
        scratch=$(mktemp -d /tmp/r90-check.XXXXXXXX)
        trap 'rm -rf -- "$scratch"' EXIT
        cd "$scratch"
        check_archive
        bash "$repo/scripts/r90/train_base.sh" --check
        "$Q1_PYTHON" "$steps" check "$scratch"
        printf 'R90 preflight passed (CPU, no training).\n'
        exit 0
        ;;
    --eval-only|--full)
        [[ $# == 3 ]] || usage
        ;;
    *) usage ;;
esac

official=$(cd "$2" && pwd -P)
out=$(realpath -m -- "$3")
if [[ $out == / || $out == "$repo" || $out == "$repo/"* ||
      $out == "$official" || $out == "$official/"* ]]; then
    printf 'Choose a clean output directory outside both repositories.\n' >&2
    exit 2
fi
if ! "$Q1_PYTHON" -c 'import sys; p = sys.argv[1]; sys.exit(not (p.isascii() and p.isprintable()))' "$out"; then
    printf 'Choose a printable ASCII output path.\n' >&2
    exit 2
fi
if [[ -e $out ]]; then
    if [[ ! -d $out || -n $(find "$out" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        printf 'Output directory must be new or empty: %s\n' "$out" >&2
        exit 2
    fi
fi

bash "$repo/scripts/r90/evaluate.sh" --check-course "$official"
if [[ $1 == --full ]]; then
    "$Q1_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "--full requires a CUDA GPU"'
    check_archive
fi

if [[ ! -d $out ]]; then
    mkdir -- "$out"
fi
cd "$out"
if [[ $1 == --full ]]; then
    export CUDA_CACHE_PATH="$out/cuda-cache"
    printf 'Stages 1–2: train C4, PPO-01–05, B-900, D1-125 and H1-100, then rebuild Cal125.\n'
    bash "$repo/scripts/r90/train_base.sh" "$out/retrain"
    "$Q1_PYTHON" "$steps" gait "$out/retrain"
    printf 'Stage 3: Cal125 → R89 uses the archived exploratory posture DAG. Refit R86 from archived R78/R64 and verify an R90 export using archived R89.\n'
    "$Q1_PYTHON" "$steps" calibration "$out/calibration"
fi

printf 'Official evaluation: use the original frozen R90 deployment ZIP.\n'
bash "$repo/scripts/r90/evaluate.sh" "$official" "$out"
"$Q1_PYTHON" "$repo/scripts/r90/verify_release.py" --official "$out/official" --previous "$version/evaluation.json"
