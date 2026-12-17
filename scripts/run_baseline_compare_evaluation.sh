#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
py=/home/intern/miniconda3/envs/instanthdr/bin/python
for scene in chair_exp4 bear_exp4; do
 for method in vanilla_3dgs offline_2d_to_3d postproc_3d_to_2d dual_sh_gain ours_lree_1ev; do
  checkpoint_method="$method"
  post=()
  if [[ "$method" == postproc_3d_to_2d ]]; then checkpoint_method=vanilla_3dgs; post=(--postproc-recurrenthdr); fi
  dest="outputs/baseline_compare_15k/$scene/$method/test_renders"
  if [[ -e "$dest" ]]; then echo "Refusing to overwrite $dest" >&2; exit 1; fi
  "$py" render.py --checkpoint "outputs/baseline_compare_15k/$scene/$checkpoint_method/checkpoint_015000.pt" --output "$dest" --components --lpips --benchmark-repeats 20 --gt-hdr-dir "outputs/overexposure_report_20261125/scenes/$scene/exr" "${post[@]}" > "outputs/baseline_compare_15k/${scene}_${method}_evaluation.log" 2>&1
 done
 "$py" scripts/baseline_compare_trajectory.py --scene "$scene" > "outputs/baseline_compare_15k/${scene}_trajectory.log" 2>&1
done
"$py" scripts/summarize_baseline_compare.py
