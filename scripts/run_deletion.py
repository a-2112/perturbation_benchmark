"""
Incremental deletion evaluation runner.
 
Replaces the three separate w2 evaluation scripts with a single CLI tool
that works with both UNet and SegFormer.
 
Two-step process:
  1. (optional) Perturbation calibration: find the best imputation scale per image
  2. Incremental deletion: progressively delete the most relevant pixels and measure Dice
 
For class_conditional imputation, calibration is unnecessary (scale=1.0 is correct),
so step 1 is skipped by default. Use --calibrate to enable it.
"""
 
import os
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
os.environ.setdefault("OMP_NUM_THREADS", "5")
 
import argparse
from collections import defaultdict
 
import numpy as np
import torch
import cv2

from perturbation_benchmark.models.builder import load_model
from perturbation_benchmark.data.sen1floods11 import load_normalized_flood_split
from perturbation_benchmark.evaluation.imputation import Impute
from perturbation_benchmark.evaluation.dice import DiceScore
from perturbation_benchmark.evaluation.incremental_deletion import IncrementalDeletion, PerturbationTester
 
CLASSES_DICT = {0: "background", 1: "water"}
 
# Cluster subsets (from t-SNE analysis)
SUBSETS = {
    0: [5, 10, 11, 18, 23, 26, 32, 62, 65, 68],
    1: [12, 30, 35, 36, 37, 42, 43, 44, 46, 53, 63, 74, 75, 85],
    2: [4, 15, 16, 19, 20, 34, 38, 39, 40, 41, 45, 50, 51, 55, 56, 58, 59, 64, 66, 76, 83],
    3: [0, 1, 3, 6, 14, 24, 27, 28, 29, 33, 47, 48, 54, 57, 61, 67,
        69, 70, 71, 72, 73, 77, 78, 79, 80, 81, 82, 84, 86, 87, 88],
    4: [2, 7, 8, 9, 13, 17, 21, 22, 25, 31, 52, 60],
}
 
 
def get_arguments():
    p = argparse.ArgumentParser(description="Incremental deletion evaluation.")
 
    # data & model
    p.add_argument("--dataset-path", default="/ste/rnd/Flood_Datasets/sen1floods11/v1.1/")
    p.add_argument("--split-csv", default="flood_test_data.csv")
    p.add_argument("--model", required=True, choices=["unet", "segformer"])
    p.add_argument("--variant", default="", help="SegFormer variant, e.g. B2")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--gpu", type=int, default=0)
 
    # image selection
    p.add_argument("--subset", type=int, default=None, choices=[0, 1, 2, 3, 4],
                   help="use a predefined cluster subset")
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="explicit image indices to evaluate")
 
    # relevance maps (one entry per strategy to compare)
    p.add_argument("--relevance-maps", nargs="+", required=True,
                   help="paths to relevance map .npy files or directories, "
                        "e.g. path/to/class_mean.npy path/to/shuffle.npy")
    p.add_argument("--method-names", nargs="+", default=None,
                   help="display names for each relevance map (same order). "
                        "Defaults to filenames.")
    p.add_argument("--window-size", type=int, default=None,
                   help="filter per-image .npy files by window size")
    p.add_argument("--stride", type=int, default=None,
                   help="filter per-image .npy files by stride")
 
    # imputation
    p.add_argument("--imputation", default="class_conditional",
                   choices=["gaussian", "class_conditional", "constant", "blur"])
    p.add_argument("--scale", type=float, default=1.0,
                   help="imputation scale (ignored if --calibrate is set)")
 
    # calibration (optional)
    p.add_argument("--calibrate", action="store_true",
                   help="run perturbation calibration to find best scale per image")
    p.add_argument("--calibration-scales", type=float, nargs="+",
                   default=[0.5, 1, 2, 4, 7, 10],
                   help="scales to test during calibration")
    p.add_argument("--calibration-samples", type=int, default=10)
 
    # deletion params
    p.add_argument("--percentage-range", type=float, nargs=3, default=[0, 1, 21],
                   help="start stop n_steps for deletion percentages")
    p.add_argument("--random-samples", type=int, default=10,
                   help="random seeds for Monte Carlo averaging")
 
    # output
    p.add_argument("--out-dir", required=True)
 
    return p.parse_args()
 
 
def load_single_relevance(path, selection, image_size=512, window_size=None, stride=None):
    """
    Load relevance maps from a stacked .npy file or a directory of per-image files.
    Returns (len(selection), 1, H, W) numpy array, indexed to match selection order.
    """
    if os.path.isfile(path):
        maps = np.load(path)
        maps = maps[selection]
    else:
        npy_files = sorted([f for f in os.listdir(path) if f.endswith(".npy")])
        if window_size is not None:
            npy_files = [f for f in npy_files if f"_w{window_size}" in f]
        if stride is not None:
            npy_files = [f for f in npy_files if f"_s{stride}" in f]
        if not npy_files:
            raise FileNotFoundError(f"No matching .npy files in {path}")
 
        # Parse image index from filename (e.g. relmap_046_w32_s32.npy -> 46)
        def parse_index(filename):
            parts = filename.replace(".npy", "").split("_")
            for part in parts:
                if part.isdigit():
                    return int(part)
            return None
 
        index_to_file = {}
        for f in npy_files:
            idx = parse_index(f)
            if idx is not None:
                index_to_file[idx] = f
 
        maps_list = []
        for idx in selection:
            if idx not in index_to_file:
                raise FileNotFoundError(
                    f"No relevance map found for image {idx} in {path}. "
                    f"Available indices: {sorted(index_to_file.keys())}")
            maps_list.append(np.load(os.path.join(path, index_to_file[idx])))
        maps = np.stack(maps_list)
 
    # Resize if needed
    if maps.shape[-1] != image_size or maps.shape[-2] != image_size:
        maps = np.stack([cv2.resize(m, (image_size, image_size),
                                    interpolation=cv2.INTER_NEAREST) for m in maps])
 
    # Add channel dim: (N, H, W) -> (N, 1, H, W)
    if maps.ndim == 3:
        maps = maps[:, np.newaxis, :, :]
 
    return maps
 
 
# ── Main ──────────────────────────────────────────────────────────────────────
 
def main():
    args = get_arguments()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    os.makedirs(args.out_dir, exist_ok=True)
 
    all_images, all_labels, _ = load_normalized_flood_split(root_path=args.dataset_path, split_filename=args.split_csv)
    if args.indices is not None:
        selection = args.indices
    elif args.subset is not None:
        selection = SUBSETS[args.subset]
    else:
        selection = list(range(len(all_images)))
 
    tag = f"{args.model}_{args.variant}".rstrip("_")
 
    # Load model
    print(f"Loading {args.model} from {args.checkpoint} ...")
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=args.checkpoint, device=device)
 
    # Load data
    print(f"Loading {len(selection)} images ...")
    images = all_images[selection]
    labels = all_labels[selection].unsqueeze(1)
 
    # Load relevance maps for each strategy
    method_names = args.method_names
    if method_names is None:
        method_names = [os.path.splitext(os.path.basename(p))[0] for p in args.relevance_maps]
 
    if len(method_names) != len(args.relevance_maps):
        raise ValueError("--method-names must have same length as --relevance-maps")
 
    print(f"Loading relevance maps for: {method_names}")
    all_maps = {}
    for name, path in zip(method_names, args.relevance_maps):
        all_maps[name] = load_single_relevance(
            path, selection, window_size=args.window_size, stride=args.stride)
 
    # Setup criterion
    criterion = DiceScore(class_num=1)
 
    # Setup imputation
    percentage_range = tuple(int(x) if x == int(x) else x for x in args.percentage_range)
    percentage_range = (args.percentage_range[0], args.percentage_range[1], int(args.percentage_range[2]))
 
    # Per-image loop
    aucs_set = defaultdict(list)
    scores_set = defaultdict(list)
 
    for i, idx in enumerate(selection):
        print(f"\nImage {idx} ({i + 1}/{len(selection)})")
 
        image = images[i].unsqueeze(0)
        label = labels[i].unsqueeze(0)
 
        # Step 1: Perturbation calibration (optional)
        if args.calibrate:
            print(f"  Calibrating imputation scale ...")
            calibration_imputer = Impute(
                type_name=args.imputation, scale=1.0,
                negative_class=0, positive_class=1, ignore_index=255)
 
            tester = PerturbationTester(
                model=model, criterion=criterion,
                imputation_method=calibration_imputer, device=str(device))
 
            cal_scores, cal_percentages = tester(
                image, label,
                scales=args.calibration_scales,
                num_samples=args.calibration_samples,
                percentage_points=15)
 
            best_scale = tester.get_best_scale(cal_scores, cal_percentages)
            print(f"  Best scale: {best_scale}")
 
            tester.plot_score_curves(
                cal_scores, cal_percentages,
                os.path.join(args.out_dir, f"calibration_img_{idx}.png"))
        else:
            best_scale = args.scale
 
        # Step 2: Incremental deletion
        print(f"  Running incremental deletion (scale={best_scale}) ...")
 
        imputer = Impute(
            type_name=args.imputation, scale=best_scale,
            negative_class=0, positive_class=1, ignore_index=255)
 
        inc_deletion = IncrementalDeletion(
            model=model, criterion=criterion,
            imputation_method=imputer, device=str(device))
 
        explanations_i = {name: maps[i:i + 1] for name, maps in all_maps.items()}
 
        scores_per_image, aucs_per_image, percentages = inc_deletion(
            image, label,
            heatmaps=explanations_i,
            percentage_range=percentage_range,
            random_samples=args.random_samples)
 
        for method in scores_per_image:
            scores_set[method].append(scores_per_image[method])
            aucs_set[method].append(aucs_per_image[method])
 
        # Per-image plot
        inc_deletion.plot_score_curve(
            percentages, scores_per_image, aucs_per_image,
            os.path.join(args.out_dir, f"deletion_img_{idx}.png"))
 
    # Aggregate across images
    scores_avg = {}
    aucs_avg = {}
 
    for method in scores_set:
        means_list = [s[0] for s in scores_set[method]]
        means_stacked = np.stack(means_list)
 
        scores_avg[method] = (np.mean(means_stacked, axis=0),
                              np.std(means_stacked, axis=0))
 
        auc_means = [a[0] for a in aucs_set[method]]
        aucs_avg[method] = (np.mean(auc_means), np.std(auc_means))
 
    # Averaged plot
    inc_deletion.plot_score_curve(
        percentages, scores_avg, aucs_avg,
        os.path.join(args.out_dir, f"deletion_avg_{tag}.png"))
 
    # Print summary
    print("\n" + "=" * 60)
    print(f"Average AUC over {len(selection)} images:")
    for method, (auc_mean, auc_std) in aucs_avg.items():
        print(f"  {method:25s}  AUC = {auc_mean:.4f} ± {auc_std:.4f}")
    print("=" * 60)
 
    # Save numerical results
    np.save(os.path.join(args.out_dir, f"scores_avg_{tag}.npy"), scores_avg)
    np.save(os.path.join(args.out_dir, f"aucs_avg_{tag}.npy"), aucs_avg)
    np.save(os.path.join(args.out_dir, f"percentages_{tag}.npy"), percentages)
    print(f"\nResults saved to {args.out_dir}")
 
 
if __name__ == "__main__":
    main()