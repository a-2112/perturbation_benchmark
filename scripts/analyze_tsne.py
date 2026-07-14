import os
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
os.environ.setdefault("OMP_NUM_THREADS", "5")
 
import argparse
 
import numpy as np
import torch
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops, perimeter
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from tqdm import tqdm

from perturbation_benchmark.models.builder import load_model
from perturbation_benchmark.data.sen1floods11 import load_flood_split_tensors
from perturbation_benchmark.data.preprocessing import normalize_sar_batch
 

def get_arguments():
    p = argparse.ArgumentParser(description="t-SNE analysis of relevance and water-shape features.")
 
    # data & model
    p.add_argument("--dataset-path", default="/ste/rnd/Flood_Datasets/sen1floods11/v1.1/")
    p.add_argument("--split-csv", default="flood_test_data.csv")
    p.add_argument("--model", required=True, choices=["unet", "segformer"])
    p.add_argument("--variant", default="", help="SegFormer variant, e.g. B2")
    p.add_argument("--checkpoint", required=True, help="path to the .pt state_dict")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
 
    # relevance maps
    p.add_argument("--relevance-path", required=True,
                   help="single stacked .npy file (N,H,W) OR directory of per-image .npy files")
    p.add_argument("--window-size", type=int, default=None,
                   help="filter .npy files by window size (e.g. 32 matches *_w32_*)")
    p.add_argument("--stride", type=int, default=None,
                   help="filter .npy files by stride (e.g. 32 matches *_s32*)")
 
    # optional: occlusion values
    p.add_argument("--occlusion-values", default=None,
                   help="path to occlusion_values .npy file (optional, adds columns to the DataFrame)")
 
    # indices
    p.add_argument("--exclude-indices", type=int, nargs="*", default=None,
                   help="image indices to exclude from the analysis (e.g. --exclude-indices 49)")
 
    # t-SNE params
    p.add_argument("--perplexity", type=float, default=12)
    p.add_argument("--tsne-seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=1000)
 
    # coloring
    p.add_argument("--color-by", default="mean_relevance_water",
                   help="DataFrame column used to color t-SNE scatter points")
    p.add_argument("--cmap", default="RdBu", help="matplotlib colormap for the scatter plot")
 
    # steps to run (all off = all on)
    p.add_argument("--features", action="store_true", help="compute and save features CSV")
    p.add_argument("--correlation", action="store_true", help="compute and save correlation matrix")
    p.add_argument("--tsne", action="store_true", help="run t-SNE and save scatter plot")
 
    # output
    p.add_argument("--out-dir", required=True, help="directory for output CSV and plots")
 
    return p.parse_args()


def predict_water_masks(model, images_normalized, device, batch_size):
    """Run the model on all images and return argmax water masks (N, H, W)."""
    masks = []
    with torch.no_grad():
        for i in range(0, images_normalized.shape[0], batch_size):
            batch = images_normalized[i:i + batch_size].to(device)
            logits = model(batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            masks.append(preds)
    return np.concatenate(masks, axis=0)
 
 
# ── Relevance map loading ────────────────────────────────────────────────────
 
def load_relevance_maps(relevance_path, n_images, exclude_indices=None, image_size=512,
                        window_size=None, stride=None):
    """
    Load relevance maps from either:
      - a single stacked .npy file (N, H, W)  — old format
      - a directory of per-image .npy files    — new format (run_perturbation.py output)
 
    When loading from a directory, window_size and stride filter filenames
    (e.g. window_size=32, stride=32 matches files containing '_w32_s32').
 
    Resizes to (image_size, image_size) if needed.
    """
    if os.path.isfile(relevance_path):
        # Single stacked array
        maps = np.load(relevance_path)
        if exclude_indices:
            keep = [i for i in range(maps.shape[0]) if i not in exclude_indices]
            maps = maps[keep]
        # Resize if needed
        if maps.shape[1] != image_size or maps.shape[2] != image_size:
            maps = np.stack([cv2.resize(m, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
                             for m in maps])
        return maps
 
    # Directory of per-image files
    npy_files = sorted([f for f in os.listdir(relevance_path) if f.endswith(".npy")])
 
    # Filter by window size and stride if specified
    if window_size is not None:
        npy_files = [f for f in npy_files if f"_w{window_size}" in f]
    if stride is not None:
        npy_files = [f for f in npy_files if f"_s{stride}" in f]
 
    if len(npy_files) == 0:
        raise FileNotFoundError(
            f"No matching .npy files in {relevance_path} "
            f"(window_size={window_size}, stride={stride})")
 
    if len(npy_files) != n_images:
        print(f"WARNING: found {len(npy_files)} .npy files but expected {n_images}. "
              f"Using the first {min(len(npy_files), n_images)}.")
 
    maps = []
    for f in npy_files[:n_images]:
        rmap = np.load(os.path.join(relevance_path, f))
        if rmap.shape != (image_size, image_size):
            rmap = cv2.resize(rmap, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
        maps.append(rmap)
 
    return np.stack(maps)
 
 
# ── Feature computation ──────────────────────────────────────────────────────
 
def compute_water_shape_features(mask):
    """Compute shape features from a binary water mask."""
    labeled = label(mask)
    props = regionprops(labeled)
 
    if len(props) == 0:
        return {
            "num_water_pixels": 0,
            "water_area_ratio": 0.0,
            "num_connected_components": 0,
            "max_size_water_component": 0.0,
            "shape_complexity": 0.0,
        }
 
    sizes = [p.area for p in props]
    perimeters = [perimeter(p.image) for p in props]
    complexities = [(per ** 2) / area if area > 0 else 0
                    for per, area in zip(perimeters, sizes)]
 
    return {
        "num_water_pixels": int(np.sum(mask)),
        "water_area_ratio": np.sum(mask) / mask.size,
        "num_connected_components": len(props),
        "max_size_water_component": float(np.max(sizes)),
        "shape_complexity": float(np.mean(complexities)),
    }
 
 
def compute_all_features(water_masks, relevance_maps, images_array):
    """
    Compute per-image features: relevance statistics, water shape, and class variance.
 
    Returns a DataFrame with one row per image.
    """
    rows = []
 
    for i in tqdm(range(len(water_masks)), desc="Computing features"):
        mask = water_masks[i]
        relevance = relevance_maps[i]
 
        water = (mask == 1)
        background = (mask == 0)
 
        water_rel = relevance[water]
        bg_rel = relevance[background]
 
        features = {
            "image_id": i,
            # relevance statistics
            "mean_relevance_water": np.mean(water_rel) if water_rel.size > 0 else 0,
            "mean_relevance_bg":    np.mean(bg_rel)    if bg_rel.size > 0    else 0,
            "median_relevance_water": np.median(water_rel) if water_rel.size > 0 else 0,
            "median_relevance_bg":    np.median(bg_rel)    if bg_rel.size > 0    else 0,
            "std_relevance_water":  np.std(water_rel)  if water_rel.size > 0 else 0,
            "std_relevance_bg":     np.std(bg_rel)     if bg_rel.size > 0    else 0,
        }
 
        # water shape features
        features.update(compute_water_shape_features(water))
 
        # class variance (average across channels, then variance per class region)
        avg_img = np.mean(images_array[i], axis=0)
        features["var_avg_water"] = float(np.var(avg_img[water]))  if water.sum() > 0      else 0.0
        features["var_avg_bg"]    = float(np.var(avg_img[background])) if background.sum() > 0 else 0.0
 
        rows.append(features)
 
    return pd.DataFrame(rows)
 
 
# ── t-SNE ─────────────────────────────────────────────────────────────────────
 
TSNE_FEATURES = [
    "mean_relevance_water",
    "mean_relevance_bg",
    "std_relevance_water",
    "std_relevance_bg",
    "water_area_ratio",
    "max_size_water_component",
    "shape_complexity",
]
 
 
def run_tsne(df, features, perplexity, seed, max_iter):
    """Run t-SNE on selected features and add TSNE1/TSNE2 columns to df."""
    X = StandardScaler().fit_transform(df[features])
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, max_iter=max_iter)
    embedding = tsne.fit_transform(X)
    df["TSNE1"] = embedding[:, 0]
    df["TSNE2"] = embedding[:, 1]
    return df
 
 
# ── Correlation matrix ────────────────────────────────────────────────────────
 
CORRELATION_FEATURES = [
    "mean_relevance_water",
    "std_relevance_water",
    "mean_relevance_bg",
    "std_relevance_bg",
    "water_area_ratio",
    "max_size_water_component",
    "shape_complexity",
]
 
 
def plot_correlation_matrix(df, out_dir, tag):
    """Compute and save a correlation matrix heatmap."""
    available = [f for f in CORRELATION_FEATURES if f in df.columns]
    corr = df[available].corr()
 
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu", vmin=-1, vmax=1, aspect="equal")
    fig.colorbar(im, ax=ax)
 
    ax.set_xticks(range(len(available)))
    ax.set_yticks(range(len(available)))
    ax.set_xticklabels(available, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(available, fontsize=9)
 
    # annotate cells
    for i in range(len(available)):
        for j in range(len(available)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
 
    fig.tight_layout()
    path = os.path.join(out_dir, f"correlation_{tag}.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Correlation matrix saved -> {path}")
 
 
# ── Plotting ──────────────────────────────────────────────────────────────────
 
def plot_tsne(df, color_by, cmap, out_dir, tag):
    """Save a labeled t-SNE scatter plot."""
    values = df[color_by]
    limit = np.percentile(np.abs(values), 75)
 
    fig, ax = plt.subplots(figsize=(12, 8))
    sc = ax.scatter(df["TSNE1"], df["TSNE2"],
                    c=values, cmap=cmap,
                    vmin=-limit, vmax=limit,
                    edgecolor="k", s=65)
    fig.colorbar(sc, ax=ax, label=color_by)
 
    ax.set_xlabel("t-SNE 1", fontsize=14)
    ax.set_ylabel("t-SNE 2", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True)
 
    for _, row in df.iterrows():
        ax.text(row["TSNE1"] + 0.1, row["TSNE2"] + 0.1,
                str(int(row["image_id"])), fontsize=8)
 
    fig.tight_layout()
    path = os.path.join(out_dir, f"tsne_{tag}_{color_by}.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Plot saved -> {path}")
 
 
# ── Main ──────────────────────────────────────────────────────────────────────
 
def main():
    args = get_arguments()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    os.makedirs(args.out_dir, exist_ok=True)
 
    # If no flags are set, run everything
    run_all = not (args.features or args.correlation or args.tsne)
    do_features    = args.features    or run_all
    do_correlation = args.correlation or run_all
    do_tsne        = args.tsne        or run_all
 
    exclude = set(args.exclude_indices) if args.exclude_indices else set()
    tag = f"{args.model}_{args.variant}".rstrip("_")
 
    # 1. Load data
    print("Loading data ...")
    images_raw, _, filenames = load_flood_split_tensors(root_path=args.dataset_path, split_filename=args.split_csv)

    if exclude:
        selected_indices = [
            index
            for index in range(len(images_raw))
            if index not in exclude
        ]

        images_raw = images_raw[selected_indices]
        filenames = [filenames[index] for index in selected_indices]
    else:
        selected_indices = list(range(len(images_raw)))

    images_norm = normalize_sar_batch(images_raw)
    images_raw = images_raw.numpy()
 
    # 2. Model predictions (water masks)
    print(f"Loading {args.model} from {args.checkpoint} ...")
    model = load_model(model_name=args.model, variant=args.variant, checkpoint_path=args.checkpoint, device=device)
    print("Predicting water masks ...")
    water_masks = predict_water_masks(model, images_norm, device, args.batch_size)
 
    # 3. Relevance maps
    print(f"Loading relevance maps from {args.relevance_path} ...")
    relevance_maps = load_relevance_maps(args.relevance_path, len(images_raw), exclude,
                                         window_size=args.window_size, stride=args.stride)
 
    # 4. Feature computation (always needed as input for correlation / t-SNE)
    print("Computing features ...")
    df = compute_all_features(water_masks, relevance_maps, images_raw)
 
    # Optional: add occlusion values
    if args.occlusion_values is not None and os.path.exists(args.occlusion_values):
        occ = np.load(args.occlusion_values)
        if exclude:
            keep = [i for i in range(occ.shape[0]) if i not in exclude]
            occ = occ[keep]
        if occ.shape[0] == len(df):
            df["occlusion_ch1"] = occ[:, 0]
            df["occlusion_ch2"] = occ[:, 1]
            print("Added occlusion values to DataFrame.")
        else:
            print(f"WARNING: occlusion array length {occ.shape[0]} != {len(df)} images, skipping.")
 
    # ── Step: features ────────────────────────────────────────────────────
    if do_features:
        csv_path = os.path.join(args.out_dir, f"features_{tag}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Features saved -> {csv_path}")
 
    # ── Step: correlation matrix ──────────────────────────────────────────
    if do_correlation:
        print("Computing correlation matrix ...")
        plot_correlation_matrix(df, args.out_dir, tag)
 
    # ── Step: t-SNE ───────────────────────────────────────────────────────
    if do_tsne:
        print("Running t-SNE ...")
        df = run_tsne(df, TSNE_FEATURES, args.perplexity, args.tsne_seed, args.max_iter)
        plot_tsne(df, args.color_by, args.cmap, args.out_dir, tag)
 
 
if __name__ == "__main__":
    main()