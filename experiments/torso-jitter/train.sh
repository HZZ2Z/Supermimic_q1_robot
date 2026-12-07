#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
source experiments/contralateral-arm/env.sh
out="$PWD/outputs/torso-jitter-1205"
method="$out/method"
mkdir -p "$method"
cp "$training_checkout/experiments/scratch-physics/ppo.py" "$method/ppo.py"
patch --quiet "$method/ppo.py" experiments/torso-jitter/ppo.patch
cp experiments/torso-jitter/highfreq.py "$method/highfreq.py"
cp "$training_checkout/experiments/scratch-physics/start_offset.py" "$method/start_offset.py"
cp "$training_checkout/experiments/scratch-physics/gait.py" "$method/gait.py"
parent="$PWD/logs/q1-pole-weaving-scratch/posture-cal125/best.pt"
for weight in 0 .03 .10 .30; do
    /home/wangzihe/miniconda3/envs/env_q1/bin/python -u "$method/ppo.py" --parent "$parent" \
        --parent-sha256 7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635 \
        --output "$out/w$weight" --device cpu --seed 3102027 --envs 32 --threads 5 --updates 48 \
        --report-interval 16 --actor-lr 0.000003 --critic-only-updates 8 --exploration-std .08 \
        --nominal-share .5 --force-slip --slip-fraction-weight .55 --fall-penalty 10 \
        --position-weight 1.25 --roll-weight .15 --hip-yaw-weight .10 --start-jitter --jitter-ramp-updates 16 \
        --hf-weight "$weight"
done
