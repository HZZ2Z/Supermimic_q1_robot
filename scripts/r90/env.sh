# Source from Bash before running the archived student training code.
r90_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PYTHONPATH="$r90_repo/courses/pole-weaving:$r90_repo/experiments/scratch-physics:$r90_repo/shared/supermimic:$r90_repo/shared/q1-mujoco:$r90_repo/3rdparty/SuperMimic/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
