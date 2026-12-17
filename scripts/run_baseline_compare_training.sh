#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
py=/home/intern/miniconda3/envs/instanthdr/bin/python
for scene in chair_exp4 bear_exp4; do
  for method in vanilla_3dgs offline_2d_to_3d dual_sh_gain; do
    out="outputs/baseline_compare_15k/$scene/$method"
    if [[ -e "$out" ]]; then echo "Refusing to overwrite $out" >&2; exit 1; fi
  done
done
for scene in chair_exp4 bear_exp4; do
  for method in vanilla_3dgs offline_2d_to_3d dual_sh_gain; do
    out="outputs/baseline_compare_15k/$scene/$method"
    args=(--source "outputs/overexposure_report_20261125/scenes/$scene" --output "$out" --image-glob '*_4.png' --seed 0 --max-dimension 400 --initial-points 10000 --max-points 200000 --iterations 15000 --densify-from 500 --densify-until 7000 --densify-interval 100 --latent-dim 0 --save-every 15000 --log-every 100)
    case "$method" in
      vanilla_3dgs) args+=(--baseline-supervision vanilla);;
      offline_2d_to_3d) args+=(--baseline-supervision offline --prior-dir "outputs/baseline_compare_15k/priors_400/$scene");;
      dual_sh_gain) args+=(--color-mode dual_sh_gain --decoder-warmup-steps 13500 --freeze-base-after-step 13500 --prior-dir "outputs/baseline_compare_15k/priors_400/$scene" --prior-mode final_only --consensus-start-step 0 --distill-mask-mode channel --channel-sat-threshold .985 --alpha .05 --distill-weight .1 --save-steps 13500 13501);;
    esac
    "$py" train.py "${args[@]}" > "outputs/baseline_compare_15k/${scene}_${method}.log" 2>&1
done
done
