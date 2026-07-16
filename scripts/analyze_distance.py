import os
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
os.environ.setdefault("OMP_NUM_THREADS", "5")
 
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
 
import torch
from perturbation_benchmark.data.sen1floods11 import load_normalized_flood_split
from perturbation_benchmark.attribution.perturbation import predict_probs, _class_id
from perturbation_benchmark.config import CLASSES_DICT, SUBSETS

try:
    import cmasher as cmr
    HIST_CMAP = cmr.ocean
except ImportError:
    HIST_CMAP = plt.get_cmap("GnBu")     # ocean-like fallback
 
# Pretty names for plot titles; unlisted strategies fall back to .title().
TITLE_NAMES = {"mean": "Mean", "min": "Minimum", "max": "Maximum", "class_mean": "BG Mean", 
               "constant": "Constant", "shuffle": "Shuffle", "neighbor": "Sample", "external": "External",}
 
 
def get_arguments():
    p = argparse.ArgumentParser(description="Distance-to-edge vs relevance histograms.")
 
    # data & model (for the predicted mask -> distance transform)
    p.add_argument("--dataset-path")
    p.add_argument("--split-csv", default="flood_test_data.csv")
    p.add_argument("--model", required=True, choices=["unet", "segformer"])
    p.add_argument("--variant", default="")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--attribution-class", default=None)
    p.add_argument("--classes-dict", default=None,)
 
    # where the relevance .npy maps live, and which ones to read
    p.add_argument("--results-dir")
    p.add_argument("--patch", default="quadratic", choices=["quadratic", "superpixel"])
    p.add_argument("--strategies", nargs="+", default=["class_mean", "min", "shuffle", "neighbor", "external"])
    p.add_argument("--tag", required=True, help="filename tag used by run_perturbation, e.g. w32_s32 or medium")
 
    # subset selection: indices > subset > all
    p.add_argument("--indices", type=int, nargs="+", default=None)
    p.add_argument("--subset", type=int, default=None, choices=sorted(SUBSETS))
    p.add_argument("--all", action="store_true")
 
    # histogram + output
    p.add_argument("--distance-bins", type=int, default=75)
    p.add_argument("--relevance-bins", type=int, default=75)
    p.add_argument("--out-dir")
    p.add_argument("--title", default="Relevance vs distance to the water edge")
 
    return p.parse_args()
 
 
def select_indices(args, n_total):
    if args.indices is not None:
        return args.indices
    if args.subset is not None:
        return list(SUBSETS[args.subset])
    if args.all:
        return list(range(n_total))
    raise ValueError("Choose a subset: --indices, --subset, or --all.")
 
 
def signed_distance_to_edge(class_mask):
    inside = distance_transform_edt(class_mask)            
    outside = distance_transform_edt(1 - class_mask)
    signed = outside.astype(float)
    signed[class_mask == 1] = -inside[class_mask == 1]
    return signed
 
 
def relevance_path(args, strategy, idx):
    model_variant = f"{args.model}_{args.variant}".rstrip("_")
    fname = f"relmap_{idx:03d}_{args.tag}.npy"
    return os.path.join(args.results_dir, model_variant, args.patch, strategy, fname)
 
 
def load_relevance_maps(args, strategy, indices):
    maps = []
    for idx in indices:
        path = relevance_path(args, strategy, idx)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing relevance map: {path}\n"
                                    f"Run run_perturbation.py for strategy '{strategy}' with the matching "
                                    f"--tag first.")
        maps.append(np.load(path))
    return np.stack(maps)
 
 
def average_histogram(signed_distances, relevance_maps, distance_bins, relevance_bins):
    hists = []
    for dist, rel in zip(signed_distances, relevance_maps):
        h, _, _ = np.histogram2d(dist.ravel(), rel.ravel(), bins=[distance_bins, relevance_bins])
        hists.append(h)
    return np.mean(np.stack(hists), axis=0)
 
 
def plot_histograms(histograms, distance_bins, relevance_bins_list, names, title, out_path):
    n = len(histograms)
    fig, axs = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    axs = axs[0]
 
    for i, ax in enumerate(axs):
        hist_log = np.log1p(histograms[i])
        rbins = relevance_bins_list[i]
        im = ax.imshow(hist_log.T, origin="lower", aspect="auto", cmap=HIST_CMAP,
                       extent=[distance_bins[0], distance_bins[-1], rbins[0], rbins[-1]])
        ax.set_title(names[i])
        ax.set_xlabel("Euclidean Distance")
        if i == 0:
            ax.set_ylabel("Relevance Score")
 
        ax.axvline(0, color="white", linestyle=":", linewidth=1)
        ax.axhline(0, color="white", linestyle=":", linewidth=1)
        ax.set_xlim(distance_bins[0], distance_bins[-1])
        ax.set_ylim(rbins[0], rbins[-1])
 
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("log(1 + avg. pixel count)")
 
    plt.suptitle(title, fontsize=15)
    plt.tight_layout()
    plt.subplots_adjust(top=0.86)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
 
 
def main():
    args = get_arguments()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
 
    from perturbation_benchmark.models.builder import load_model

    images, _, _ = load_normalized_flood_split(root_path=args.dataset_path, split_filename=args.split_csv)
    images = images.numpy()
    
    indices = select_indices(args, len(images))
    print(f"Processing {len(indices)} image(s): {indices}")
 
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=args.checkpoint, device=device)
    attribution_id = _class_id(CLASSES_DICT, args.attribution_class)
 
    signed_distances = []
    for idx in indices:
        probs = predict_probs(model, images[idx], device)
        mask = (np.argmax(probs, axis=0) == attribution_id).astype(int)
        signed_distances.append(signed_distance_to_edge(mask))
    signed_distances = np.stack(signed_distances)

    distance_bins = np.linspace(signed_distances.min(), signed_distances.max(), num=args.distance_bins)
 
    histograms, relevance_bins_list, names = [], [], []
    for strategy in args.strategies:
        rel_maps = load_relevance_maps(args, strategy, indices)
        rbins = np.linspace(rel_maps.min(), rel_maps.max(), num=args.relevance_bins)
        histograms.append(average_histogram(signed_distances, rel_maps, distance_bins, rbins))
        relevance_bins_list.append(rbins)
        names.append(TITLE_NAMES.get(strategy, strategy.title()))
 
    label = ("idx" + "_".join(map(str, indices))) if args.indices is not None \
        else (f"subset{args.subset}" if args.subset is not None else "all")
    out_path = os.path.join(args.out_dir, f"hist_{args.patch}_{args.tag}_{label}.png")
    plot_histograms(histograms, distance_bins, relevance_bins_list, names, args.title, out_path)
    print(f"Saved {out_path}")
 
 
if __name__ == "__main__":
    main()
