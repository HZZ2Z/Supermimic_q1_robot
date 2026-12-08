#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: evaluate.sh COURSE_CHECKOUT NEW_OUTPUT_DIR' >&2; exit 2; }
course=$(cd "$1" && pwd -P)
out=$(realpath -m "$2")
pkg=$(cd "$(dirname "$0")" && pwd -P)
[[ $(git -C "$course" rev-parse HEAD) == a16664cc2ff785dac42943b9ce3b55958f51cd3d ]] || { echo 'Use course commit a16664cc.' >&2; exit 2; }
(cd "$pkg/policy" && sha256sum -c SHA256SUMS)
mkdir -- "$out"
cd "$course"
export PYTHONPATH="$course/shared/supermimic:$course/shared/q1-mujoco:$course/courses/pole-weaving:$pkg/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m course_evaluation --task kicking --checkpoint "$pkg/policy/kicking.pt" --output "$out/kicking.json"
python -m kicking.audit "$out/kicking.json" --checkpoint "$pkg/policy/kicking.pt"
