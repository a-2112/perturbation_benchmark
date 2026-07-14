"""
Core perturbation loop for perturbation-based XAI on segmentation models.
 
This module is task-agnostic. It explains the prediction of one *attribution
class* for any semantic-segmentation model:
 
    flood mapping    -> attribution_class = "water"
 
For one image it:
    1. runs the model once to get the original class probabilities,
    2. defines the attribution area (all pixels predicted as the attribution class),
    3. generates regions (quadratic windows or superpixels),
    4. for each region (repeated over samples for stochastic strategies):
         - perturbs that region,
         - re-runs the model,
         - measures the change in the attribution-class probability over the
           attribution area, with the perturbed region itself masked out so its
           large local change doesn't bias the score,
    5. returns one relevance score per region (per sample).
 
Turning those per-region scores into a full-resolution relevance map is done
separately in relevance.py, because the assembly differs for windows vs segments.
"""
 
from dataclasses import dataclass, field
 
import numpy as np
import torch
 
from .regions import quadratic_regions, superpixel_regions
from .replacements import (compute_global_value, perturb_region, choose_source_image,
                          precompute_neighbor_stats, is_stochastic, ALL_STRATEGIES)
 
 
@dataclass
class PerturbationConfig:
    # what kind of region and how to fill it
    patch: str = "quadratic"                 # 'quadratic' | 'superpixel'
    strategy: str = "mean"                   # any of ALL_STRATEGIES
 
    # class setup -- configure these for your task
    classes_dict: dict = field(default_factory=lambda: {0: "background", 1: "foreground"})
    attribution_class: str = "foreground"    # the class whose prediction you explain
 
    # quadratic params
    window_size: int = 128
    stride: int = 128
 
    # superpixel params
    n_segments: int = 500
    compactness: float = 0.1
    sigma: float = 2.0
 
    # stochastic params (shuffle / neighbor / external)
    no_samples: int = 1
    seed_dict: dict = None                   # {sample_index: seed}; falls back to range()
    margin_size: int = 32                    # neighbor only
    external_images: object = None           # (N, C, H, W) array; external only
    image_idx: int = None                    # index of the current image in external_images
 
    # deterministic params
    constant: float = 0.0                    # constant only
    class_mask: object = None                # class_mean only; explicit (H, W) mask overrides below
    class_mean_class: str = None             # class_mean only; name of the class whose mean to use.
                                             # If None, uses all pixels NOT predicted as attribution_class.
 
 
def _class_id(classes_dict, class_name):
    for key, value in classes_dict.items():
        if value == class_name:
            return key
    raise ValueError(f"Class '{class_name}' not found in classes_dict {classes_dict}.")
 
 
def predict_probs(model, image_chw, device):
    """Run the model on a single (C, H, W) image and return softmax probs (C, H, W)."""
    x = torch.from_numpy(np.ascontiguousarray(image_chw)).unsqueeze(0).float().to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    return probs.squeeze(0).cpu().numpy()
 
 
def occlude_image(*args, **kwargs):
    """Deprecated alias kept for convenience; use perturb_image()."""
    return perturb_image(*args, **kwargs)
 
 
def perturb_image(image, model, device, config):
    """
    Run the perturbation loop for one image.
 
    Parameters
    ----------
    image  : (C, H, W) normalized numpy array
    model  : callable (1, C, H, W) tensor -> (1, C, H, W) logits, in eval mode
    device : torch device
    config : PerturbationConfig
 
    Returns
    -------
    scores : (n_samples, n_regions) array of relevance scores
    layout : dict describing the regions, consumed by relevance.py
             - patch, image_shape (H, W)
             - quadratic: grid_shape, window_size, stride
             - superpixel: segments (H, W), region_masks
    """
    if config.strategy not in ALL_STRATEGIES:
        raise ValueError(f"Unknown strategy '{config.strategy}'. Choose from {ALL_STRATEGIES}.")
 
    channels, height, width = image.shape
    attribution_id = _class_id(config.classes_dict, config.attribution_class)
 
    # 1. original probabilities + 2. attribution area
    probs = predict_probs(model, image, device)
    original_attribution = probs[attribution_id]                     # (H, W)
    attribution_mask = (np.argmax(probs, axis=0) == attribution_id)
 
    # 3. regions
    if config.patch == "quadratic":
        region_masks, grid_shape = quadratic_regions(height, width,
                                                      config.window_size, config.stride)
        segments = None
    elif config.patch == "superpixel":
        region_masks, segments = superpixel_regions(image, config.n_segments,
                                                     config.compactness, config.sigma)
        grid_shape = None
    else:
        raise ValueError(f"Unknown patch type '{config.patch}'.")
 
    # deterministic strategies: one global value, one sample
    stochastic = is_stochastic(config.strategy)
    n_samples = config.no_samples if stochastic else 1
 
    global_value = None
    if not stochastic:
        class_mask = config.class_mask
        if config.strategy == "class_mean" and class_mask is None:
            if config.class_mean_class is not None:
                reference_id = _class_id(config.classes_dict, config.class_mean_class)
                class_mask = (np.argmax(probs, axis=0) == reference_id)
            else:
                # default: mean over every pixel not predicted as the attribution class
                class_mask = ~attribution_mask
        global_value = compute_global_value(image, config.strategy,
                                            constant=config.constant, class_mask=class_mask)
 
    # neighbor margins/statistics depend only on geometry, not on the sample,
    # so compute them once for all regions instead of every sample.
    neighbor_stats = None
    if config.strategy == "neighbor":
        neighbor_stats = precompute_neighbor_stats(image, region_masks, config.margin_size)
 
    # 4. the loop
    n_regions = len(region_masks)
    scores = np.zeros((n_samples, n_regions), dtype=float)
 
    for s in range(n_samples):
        seed = config.seed_dict[s] if config.seed_dict is not None else s
        rng = np.random.default_rng(seed)
 
        source_image = None
        if config.strategy == "external":
            source_image = choose_source_image(config.external_images, config.image_idx, rng)
 
        if stochastic and n_samples > 1:
            print(f"    ... sample {s + 1}/{n_samples} ...")
 
        for k, region_mask in enumerate(region_masks):
            perturbed = perturb_region(image, region_mask, config.strategy,
                                       global_value=global_value, rng=rng,
                                       margin_size=config.margin_size,
                                       source_image=source_image,
                                       neighbor_stats=neighbor_stats[k] if neighbor_stats else None)
 
            perturbed_attribution = predict_probs(model, perturbed, device)[attribution_id]
            difference = original_attribution - perturbed_attribution          # O - V
 
            # zero the perturbed region out of the attribution area to avoid bias
            attribution = attribution_mask & ~region_mask
            denom = attribution.sum()
            scores[s, k] = (difference * attribution).sum() / denom if denom > 0 else 0.0
 
    layout = {
        "patch": config.patch,
        "image_shape": (height, width),
        "grid_shape": grid_shape,
        "window_size": config.window_size,
        "stride": config.stride,
        "segments": segments,
        "region_masks": region_masks,
    }
    return scores, layout