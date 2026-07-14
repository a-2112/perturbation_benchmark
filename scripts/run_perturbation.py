"""
Config-driven runner for perturbation-based XAI.
 
Replaces the per-strategy runner scripts with one entry point. Pick the model,
the checkpoint, the patch type and the replacement strategy on the command line;
the script computes a relevance map for every test image and saves it.
 
Examples
--------
# quadratic, non-overlapping 32x32 windows, fill with per-channel mean, U-Net
python run_perturbation.py --model unet \
    --checkpoint checkpoints/unet__100epochs.pt \
    --patch quadratic --strategy mean --window-size 32 --stride 32
 
# quadratic, overlapping, shuffle with 5 stochastic samples, SegFormer B1
python run_perturbation.py --model segformer --variant B1 \
    --checkpoint checkpoints/segformer_B1_100epochs.pt \
    --patch quadratic --strategy shuffle --window-size 32 --stride 16 --no-samples 5
 
# superpixels (small preset), neighbor sampling
python run_perturbation.py --model unet --checkpoint checkpoints/unet__100epochs.pt \
    --patch superpixel --segment-preset small --strategy neighbor \
    --no-samples 4 --margin-size 32
"""
 
import os
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
os.environ.setdefault("OMP_NUM_THREADS", "5")
 
import argparse
 
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")            # no display on the cluster
import matplotlib.pyplot as plt

from perturbation_benchmark.models.builder import load_model 
from perturbation_benchmark.data.sen1floods11 import load_normalized_flood_split
from perturbation_benchmark.attribution.perturbation import PerturbationConfig, perturb_image 
from perturbation_benchmark.attribution.relevance import build_relevance_map, symmetric_range
from perturbation_benchmark.attribution.regions import SUPERPIXEL_PRESETS

# Task setup. Change these for another segmentation task.
CLASSES_DICT = {0: "background", 1: "water"}
 
 
def get_arguments():
    p = argparse.ArgumentParser(description="Perturbation-based XAI runner.")
 
    # data & model
    p.add_argument("--dataset-path", default="/ste/rnd/Flood_Datasets/sen1floods11/v1.1/")
    p.add_argument("--split-csv", default="flood_test_data.csv")
    p.add_argument("--model", required=True, choices=["unet", "segformer"])
    p.add_argument("--variant", default="", help="SegFormer variant, e.g. B1")
    p.add_argument("--checkpoint", required=True, help="path to the .pt state_dict")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--results-dir", default="/ste/rnd/User/schl_a6/occlusion_paper/review/old_unet")
    p.add_argument("--limit", type=int, default=None,
                   help="only process the first N images (debugging)")
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="process only these image indices, e.g. --indices 46")
 
    # perturbation setup
    p.add_argument("--patch", default="quadratic", choices=["quadratic", "superpixel"])
    p.add_argument("--strategy", default="mean",
                   choices=["constant", "mean", "min", "max", "class_mean",
                            "shuffle", "neighbor", "external"])
    p.add_argument("--attribution-class", default="water")
 
    # quadratic
    p.add_argument("--window-size", type=int, default=128)
    p.add_argument("--stride", type=int, default=128)
 
    # superpixel
    p.add_argument("--segment-preset", default=None, choices=list(SUPERPIXEL_PRESETS))
    p.add_argument("--n-segments", type=int, default=500)
    p.add_argument("--compactness", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=2.0)
 
    # strategy params
    p.add_argument("--constant", type=float, default=0.0)
    p.add_argument("--class-mean-class", default=None,
                   help="class name whose mean fills the region (class_mean only)")
    p.add_argument("--no-samples", type=int, default=1)
    p.add_argument("--margin-size", type=int, default=32)
    p.add_argument("--master-seed", type=int, default=0)
 
    return p.parse_args()
 
 
def make_seed_dict(no_samples, master_seed):
    """Reproducible per-sample seeds (replaces the old hand-written seed_dict)."""
    rng = np.random.default_rng(master_seed)
    return {i: int(rng.integers(0, 1_000_000)) for i in range(no_samples)}
 
 
def build_config(args, external_images=None):
    cfg = PerturbationConfig(
        patch=args.patch,
        strategy=args.strategy,
        classes_dict=CLASSES_DICT,
        attribution_class=args.attribution_class,
        window_size=args.window_size,
        stride=args.stride,
        n_segments=args.n_segments,
        compactness=args.compactness,
        sigma=args.sigma,
        no_samples=args.no_samples,
        seed_dict=make_seed_dict(args.no_samples, args.master_seed),
        margin_size=args.margin_size,
        constant=args.constant,
        class_mean_class=args.class_mean_class,
        external_images=external_images,
    )
    if args.patch == "superpixel" and args.segment_preset is not None:
        preset = SUPERPIXEL_PRESETS[args.segment_preset]
        cfg.n_segments = preset["n_segments"]
        cfg.compactness = preset["compactness"]
        cfg.sigma = preset["sigma"]
    return cfg
 
 
def save_outputs(relevance_map, display_image, out_dir, stem):
    """Save the map as .npy and a PNG overlay (grayscale input + diverging heatmap)."""
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{stem}.npy"), relevance_map)
 
    limit = symmetric_range(relevance_map)
    fig, ax = plt.subplots(1, 1)
    ax.imshow(display_image, cmap="gray")
    heat = ax.imshow(relevance_map, cmap="RdBu", vmax=limit, vmin=-limit, alpha=0.8)
    fig.colorbar(heat, ax=ax)
    ax.axis("off")
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
 
 
def run_perturbation(images, filenames, model, device, args):
    """Compute and save a relevance map for every image. Returns the list of maps."""
    needs_external = (args.strategy == "external")
    out_dir = os.path.join(args.results_dir,
                           f"{args.model}_{args.variant}".rstrip("_"),
                           args.patch, args.strategy)
 
    if args.indices is not None:
        indices = args.indices
    elif args.limit is not None:
        indices = list(range(min(args.limit, len(images))))
    else:
        indices = list(range(len(images)))
 
    maps = []
    for count, idx in enumerate(indices, start=1):
        print(f"Processing image {idx} ({count}/{len(indices)}) ...")
        image = images[idx]                                 # (C, H, W)
 
        cfg = build_config(args, external_images=images if needs_external else None)
        cfg.image_idx = idx
 
        scores, layout = perturb_image(image, model, device, cfg)
        relevance_map = build_relevance_map(scores, layout)
        maps.append(relevance_map)
 
        if args.patch == "quadratic":
            stem = f"relmap_{idx:03d}_w{args.window_size}_s{args.stride}"
        else:
            tag = args.segment_preset or f"n{cfg.n_segments}"
            stem = f"relmap_{idx:03d}_{tag}"
 
        save_outputs(relevance_map, image[1], out_dir, stem)
 
    print(f"\nSaved {len(indices)} relevance map(s) to {out_dir}")
    return maps
 
 
def main():
    args = get_arguments()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
 
    print("Loading data ...")
    images, _, filenames = load_normalized_flood_split(root_path=args.dataset_path, split_filename=args.split_csv)
    images = images.numpy()
 
    print(f"Loading {args.model} {args.variant} from {args.checkpoint} ...")
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=args.checkpoint, device=device)
 
    run_perturbation(images, filenames, model, device, args)
 
 
if __name__ == "__main__":
    main()