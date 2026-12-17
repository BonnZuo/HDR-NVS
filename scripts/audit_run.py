"""Audit a real-data checkpoint against its initialization and optional resumed run.

Writes metrics, unclipped novel-view HDR, a comparison image and a training plot.
Matplotlib is optional and used only for the training plot.
"""
import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw
import torch

from hdr_nvs import GaussianModel, SpecularDecoder
from hdr_nvs.camera import Camera
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, linear_to_srgb
from hdr_nvs.losses import ssim
from hdr_nvs.renderer import render


def to_pil(image):
    array = (linear_to_srgb(image[0]).permute(1, 2, 0).clamp(0, 1)*255).round().byte().cpu().numpy()
    return Image.fromarray(array)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--resumed")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    model, decoder, _, saved = load_checkpoint(args.checkpoint)
    c = saved["config"]
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    scene = SceneDataset(c["source"], c["max_dimension"], c["image_glob"], c["color_space"],
                         c["white_background"], c["eval_every"], c["seed"], c["initial_points"])
    initial = GaussianModel(c["sh_degree"], c["latent_dim"])
    selection = torch.randperm(len(scene.points))[:c["initial_points"]]
    initial.create_from_pcd(scene.points[selection], scene.colors[selection], scene.extent)
    initial_decoder = SpecularDecoder(c["latent_dim"], c["hidden_dim"]).cuda()
    resumed = load_checkpoint(args.resumed)[:2] if args.resumed else None
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    background = [1, 1, 1] if c["white_background"] else [0, 0, 0]
    results, gallery, resume_mse = [], [], []
    for obs in scene.test:
        target = scene.target(obs)
        before = render(obs.camera, initial, initial_decoder, background)
        after = render(obs.camera, model, decoder, background)
        row = {"view": obs.camera.name}
        for name, prediction in (("initial", before), ("trained", after)):
            mse = (prediction["ldr"]-target).square().mean().clamp_min(1e-12)
            row[name+"_psnr_linear"] = float(-10*torch.log10(mse))
            row[name+"_ssim_linear"] = float(ssim(prediction["ldr"], target))
        row["hdr_max"] = float(after["hdr"].max())
        if resumed:
            again = render(obs.camera, *resumed, background)
            resume_mse.append(float((after["ldr"]-again["ldr"]).square().mean()))
            row["resumed_psnr_linear"] = float(-10*torch.log10((again["ldr"]-target).square().mean()))
        results.append(row)
        gallery.append([to_pil(target), to_pil(before["ldr"]), to_pil(after["ldr"]),
                        to_pil(after["hdr"]/(1+after["hdr"]))])
    if not results:
        raise ValueError("Audit requires held-out views")
    width = max(img.width for row in gallery for img in row)
    height = max(img.height for row in gallery for img in row)
    sheet = Image.new("RGB", (width*4, (height+20)*len(gallery)+25), "white")
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(("Target LDR", "Before training", "After training", "HDR / (1 + HDR)")):
        draw.text((col*width+4, 5), title, fill="black")
    for row, images in enumerate(gallery):
        for col, img in enumerate(images):
            sheet.paste(img, (col*width, 25+row*(height+20)))
        draw.text((4, 25+row*(height+20)+height+2), results[row]["view"], fill="black")
    sheet.save(output/"heldout_comparison.png")
    # Perturb a held-out camera to an unseen pose; no target image is used here.
    base = scene.test[0].camera
    c2w = torch.linalg.inv(base.world_to_camera)
    c2w[:3, 3] += c2w[:3, 0]*scene.extent*0.025
    novel_camera = Camera(torch.linalg.inv(c2w), base.intrinsics.clone(), base.width, base.height, "novel")
    camera_json = [{"name": "novel", "width": base.width, "height": base.height,
                    "intrinsics": base.intrinsics.tolist(), "world_to_camera": novel_camera.world_to_camera.tolist()}]
    (output/"novel_cameras.json").write_text(json.dumps(camera_json, indent=2)+"\n")
    novel = render(novel_camera, model, decoder, background)
    hdr = novel["hdr"][0].permute(1, 2, 0).cpu().numpy()
    assert hdr.dtype == np.float32 and np.isfinite(hdr).all() and hdr.min() >= 0
    np.save(output/"novel_hdr.npy", hdr)
    to_pil(novel["hdr"]/(1+novel["hdr"])).save(output/"novel_tonemapped.png")
    summary = {"checkpoint_step": saved["step"], "train_views": len(scene.train),
               "heldout_views": len(scene.test), "initial_gaussians": len(initial.get_xyz),
               "trained_gaussians": len(model.get_xyz), "per_view": results,
               "novel_hdr_min": float(hdr.min()), "novel_hdr_max": float(hdr.max())}
    for stage in ("initial", "trained"):
        for metric in ("psnr_linear", "ssim_linear"):
            key = f"{stage}_{metric}"
            summary["mean_"+key] = float(np.mean([r[key] for r in results]))
    if resumed:
        summary["resume_vs_continuous_ldr_rmse"] = float(np.sqrt(np.mean(resume_mse)))
        summary["mean_resumed_psnr_linear"] = float(np.mean([r["resumed_psnr_linear"] for r in results]))
    (output/"audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    metrics_file = Path(args.checkpoint).parent/"train_metrics.jsonl"
    if metrics_file.exists():
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            rows = [json.loads(line) for line in metrics_file.read_text().splitlines()]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3))
            axes[0].plot([r["step"] for r in rows], [r["total"] for r in rows], marker=".")
            axes[0].set(xlabel="Step", ylabel="Total loss", title="Random training views")
            axes[1].plot([r["step"] for r in rows], [r["gaussians"] for r in rows], marker=".")
            axes[1].set(xlabel="Step", ylabel="Gaussian count", title="Densification and pruning")
            fig.tight_layout()
            fig.savefig(output/"training_curves.png", dpi=160)
            plt.close(fig)
        except ImportError:
            print("matplotlib unavailable; skipping optional training plot")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
