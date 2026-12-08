#!/usr/bin/env bash
# Run at the root of the pinned course repository. Never overwrite a frozen run.
set -eu
out="${1:-logs/kick-reproduction}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if test -e "$out"; then echo "Use a fresh output directory: $out" >&2; exit 1; fi
python -m kicking.train --out "$out/base" --updates 300 --save 20 --threads 8 --ramp 215 --kick 0
python -m kicking.train --out "$out/drive" --updates 300 --save 20 --threads 8 --ramp 215
python -m kicking.train --out "$out/aim" --start "$out/drive/u0240.pt" --seed 1963 \
  --updates 120 --save 20 --threads 6 --level 1 --noise .19 --lr .00032 --aim 1.6
python -m kicking.validate "$out/base" 120 180 240 300
python -m kicking.validate "$out/drive" 120 180 240 300
python -m kicking.validate "$out/aim" 60 120
python -m kicking.freeze "$out" "$out/frozen"
python -m kicking.train --out "$out/line" --start "$out/aim/u0120.pt" --seed 8317 \
  --updates 150 --save 30 --threads 8 --level 1 --noise .092 --lr .00016 --aim 1.6 --placement 2.0
python -m kicking.placement "$out/holdout" --evaluate "$out/aim/u0120.pt" "$out/line"/u*.pt
python -m kicking.placement "$out/holdout" --select "$out" "$out/line"
python -m kicking.train --out "$out/goal" --start "$out/line/u0120.pt" --seed 9547 \
  --updates 120 --save 40 --threads 8 --level 1 --noise .066 --lr .00011 --aim 1.6 --placement 2 --finish
python -m kicking.placement "$out/validation" --finish --evaluate "$out/aim/u0120.pt" "$out/line/u0120.pt" "$out/goal"/u*.pt
python -m kicking.placement "$out/validation" --finish --select "$out" "$out/goal"
for name in kicking no_ball baseline previous placement; do
  case "$name" in
    baseline) actor="$out/frozen/baseline.pt" ;;
    previous) actor="$out/frozen/kicking.pt" ;;
    placement) actor="$out/holdout/frozen/kicking.pt" ;;
    *) actor="$out/validation/frozen/$name.pt" ;;
  esac
  python -m course_evaluation --task kicking --checkpoint "$actor" --output "$out/reports/$name.json"
  python -m kicking.audit "$out/reports/$name.json" --checkpoint "$actor"
done
