#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd -P)
python_bin=${Q1_PYTHON:-python}
installer="$repo/courses/pole-weaving/policies/r90"

validate_course() {
    if [[ $(git -C "$official" rev-parse HEAD) != 2fe66a5867559ad4799e2fab62c4d0431354c37a ||
          $(git -C "$official/3rdparty/SuperMimic" rev-parse HEAD) != 118338b19dcd14f768d1e7de5a48d04b78987688 ||
          -n $(git --no-optional-locks -C "$official" status --porcelain --untracked-files=no) ||
          -n $(git --no-optional-locks -C "$official/3rdparty/SuperMimic" status --porcelain --untracked-files=no) ]]; then
        printf 'The official course and SuperMimic must use their pinned revisions with clean tracked files.\n' >&2
        exit 2
    fi
}

if [[ ${1:-} == --check-course ]]; then
    official=$(cd "$2" && pwd -P)
    validate_course
    exit 0
fi

official=$(cd "${1:?Usage: evaluate.sh OFFICIAL_REPO CLEAN_OUTPUT_DIRECTORY}" && pwd -P)
result=$(realpath -m "${2:?Pass a new output directory}")
validate_course
if [[ $result == / || $result == "$repo" || $result == "$repo/"* ||
      $result == "$official" || $result == "$official/"* ]]; then
    printf 'Choose an output directory outside both repositories.\n' >&2
    exit 2
fi
(cd "$installer" && sha256sum -c SHA256SUMS)
mkdir -p "$result"
if [[ -e $result/unpacked_policy || -L $result/unpacked_policy ||
      -e $result/official || -L $result/official ]]; then
    printf 'Evaluation output already exists in %s.\n' "$result" >&2
    exit 2
fi
mkdir "$result/unpacked_policy" "$result/official"
"$python_bin" -m zipfile -e "$installer/q1_student_posture.zip" "$result/unpacked_policy"
cmp "$installer/policy.pt" "$result/unpacked_policy/policy.pt"
cmp "$installer/student_posture.py" "$result/unpacked_policy/student_posture.py"

# Keep MuJoCo's working directory and the vendor motion cache in the run output.
work="$result/official/.work"
config=courses/pole-weaving/pole_task/config.json
mkdir -p "$work/$(dirname "$config")"
cp "$official/$config" "$work/$config"
cd "$work"
export PYTHONPATH="$result/unpacked_policy:$official/shared/supermimic:$official/courses/pole-weaving:$official/shared/q1-mujoco:$official/3rdparty/SuperMimic/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" - "$result" <<'PY'
from functools import partial
from pathlib import Path
import runpy
import sys

from pole_task import data

result = Path(sys.argv[1])
data.Q1Motions = partial(data.Q1Motions, cache_dir=Path.cwd() / "motion-cache")
sys.argv = ["course_evaluation", "--task", "pole-weaving", "--policy", "student_posture:load",
            "--checkpoint", str(result / "unpacked_policy/policy.pt"), "--episodes", "40",
            "--device", "cpu", "--output", str(result / "official/evaluation.json")]
runpy.run_module("course_evaluation", run_name="__main__", alter_sys=True)
PY
