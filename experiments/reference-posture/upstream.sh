#!/usr/bin/env bash
set -eu
project=$(cd "$(dirname "$0")/../.." && pwd -P)
repo=${Q1_OFFICIAL_REPO:?Set Q1_OFFICIAL_REPO to a checkout of the upstream course}
expected=2fe66a5867559ad4799e2fab62c4d0431354c37a
test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
export PYTHONPATH="$repo/shared/supermimic:$repo/courses/pole-weaving:$repo/shared/q1-mujoco"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
checkpoint=$(realpath "$1")
output=$(realpath -m "$2")
shift 2
cd "$repo"
exec "${Q1_PYTHON:-python}" "$project/experiments/reference-posture/course.py" "$checkpoint" "$output" "$@"
