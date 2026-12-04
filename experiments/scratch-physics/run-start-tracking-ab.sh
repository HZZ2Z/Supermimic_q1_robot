#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="courses/pole-weaving:shared/supermimic:shared/q1-mujoco"
python_bin="${Q1_PYTHON:-python}"
base=logs/q1-pole-weaving-scratch
parent="checkpoints/PPO-05/best.pt"
mkdir -p "$base"
control="$base/start-tracking-a"
stronger="$base/start-tracking-b"
exec 9>"$base/.start-tracking-ab.lock"
if ! flock -n 9; then
    echo "A/B 已在运行，请查看对应组的 console.log。" >&2
    exit 1
fi
run_group() {
    local dir=$1 backup
    shift
    if [[ -f "$dir/.training-complete" && -s "$dir/best.pt" && -s "$dir/latest.pt" ]]; then
        echo "$dir 已完成，沿用已保存的检查点。"
        return
    fi
    if [[ -d "$dir" ]]; then
        backup=$(mktemp -d "$dir.interrupted.XXXXXX")
        mv -- "$dir" "$backup/run"
        echo "上次运行已保留在 $backup/run，本组将从 PPO-05 重新开始。"
    fi
    "$python_bin" -u -m pole_task.training --run-name "${dir##*/}" "$@" \
        2>&1 | tee -a "$dir.console.log"
    test -s "$dir/best.pt" && test -s "$dir/latest.pt" || return 1
    touch "$dir/.training-complete"
}
run_group "$control" --position-weight 1.0
run_group "$stronger"
"$python_bin" -u experiments/scratch-physics/compare_start_tracking.py \
    "$parent" "$control/best.pt" "$stronger/best.pt" \
    --output outputs/scratch-B2400-comparison/start-tracking-ab/comparison.json
