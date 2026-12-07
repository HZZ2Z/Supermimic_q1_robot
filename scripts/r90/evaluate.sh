#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd -P)
official=$(cd "${1:?Usage: evaluate.sh OFFICIAL_REPO CLEAN_OUTPUT_DIRECTORY}" && pwd -P)
result=$(realpath -m "${2:?Pass a new output directory}")
python_bin=${Q1_PYTHON:-python}
installer="$repo/courses/pole-weaving/policies/r90"

test "$(git -C "$official" rev-parse HEAD)" = 2fe66a5867559ad4799e2fab62c4d0431354c37a
test "$(git -C "$official/3rdparty/SuperMimic" rev-parse HEAD)" = 118338b19dcd14f768d1e7de5a48d04b78987688
test -z "$(git -C "$official" status --porcelain --untracked-files=no)"
mkdir -p "$result"
mkdir "$result/unpacked_policy" "$result/official"

(cd "$installer" && sha256sum -c SHA256SUMS)
"$python_bin" -m zipfile -e "$installer/q1_student_posture.zip" "$result/unpacked_policy"
cmp "$installer/policy.pt" "$result/unpacked_policy/policy.pt"
cmp "$installer/student_posture.py" "$result/unpacked_policy/student_posture.py"

cd "$official"
export PYTHONPATH="$result/unpacked_policy:$official/shared/supermimic:$official/courses/pole-weaving:$official/shared/q1-mujoco:$official/3rdparty/SuperMimic/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -m course_evaluation --task pole-weaving --policy student_posture:load \
  --checkpoint "$result/unpacked_policy/policy.pt" --episodes 40 --device cpu \
  --output "$result/official/evaluation.json"
