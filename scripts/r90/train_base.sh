#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$r90_repo"

python_bin=${Q1_PYTHON:-python}
archive="$r90_repo/logs/r90-no-warmup"
if [[ ${1:-} == --check ]]; then
  for stage in physics-c4 physics-ppo-{01..05} start-tracking-b; do
    "$python_bin" "$archive/$stage/trainer.py" --help >/dev/null
  done
  printf 'Seven archived training entry points loaded.\n'
  exit 0
fi
out=$(realpath -m "${1:?Usage: train_base.sh NEW_OUTPUT_DIRECTORY or --check}")
mkdir "$out"
cd "$out"
data="$r90_repo/experiments/scratch-physics/data"

"$python_bin" "$archive/physics-c4/trainer.py" \
  --dataset "$data/v1" --dataset "$data/v2" --dataset "$data/v3" --dataset "$data/v4" \
  --select-source-per-case --tracking-residual --standardize --startup-sampling \
  --updates 6000 --eval-interval 500 --seed 20261103 --output "$out/physics-c4"

ppo() {
  stage=$1
  parent=$2
  shift 2
  "$python_bin" "$archive/$stage/trainer.py" --parent "$out/$parent/best.pt" --output "$out/$stage" "$@"
}

ppo physics-ppo-01 physics-c4 --updates 300 --envs 64
ppo physics-ppo-02 physics-ppo-01 --updates 1000 --envs 64 --actor-lr 7e-5 \
  --exploration-std .14 --critic-only-updates 30 --report-interval 50
ppo physics-ppo-03 physics-ppo-02 --updates 1000 --envs 96 --actor-lr 6e-5 \
  --exploration-std .15 --critic-only-updates 30 --report-interval 50 \
  --nominal-share .5 --slip-fraction-weight .25 --fall-penalty 10
ppo physics-ppo-04 physics-ppo-03 --updates 1500 --envs 96 --actor-lr 5e-5 \
  --exploration-std .12 --critic-only-updates 30 --report-interval 50 \
  --nominal-share .5 --slip-fraction-weight .35 --fall-penalty 10
ppo physics-ppo-05 physics-ppo-04 --updates 1000 --envs 96 --actor-lr 3.5e-5 \
  --exploration-std .10 --critic-only-updates 30 --report-interval 50 \
  --nominal-share .5 --slip-fraction-weight .55 --fall-penalty 10 --force-slip
ppo start-tracking-b physics-ppo-05 --updates 1000 --envs 96 --seed 3102027 --actor-lr 3.5e-5 \
  --exploration-std .10 --critic-only-updates 30 --report-interval 100 \
  --nominal-share .5 --slip-fraction-weight .55 --fall-penalty 10 --force-slip \
  --start-jitter --position-weight 1.25
