"""
Replacement strategies for perturbation-based XAI.
 
Eight ways to perturb a single region of the input:
 
    Deterministic (one global value, computed once per image, reused for every region):
        constant   - a fixed user-supplied value
        mean       - per-channel mean of the whole image
        min        - per-channel minimum
        max        - per-channel maximum
        class_mean - per-channel mean over the pixels of a given class
 
    Stochastic (a fresh draw per region; repeat with several seeds and average
                the resulting relevance maps in the relevance module):
        shuffle    - permute the pixel values inside the region (per channel)
        neighbor   - sample a constant from a Normal fitted to a ring of
                     `margin_size` pixels around the region (per channel)
        external   - paste a same-sized patch taken from a different image
 
Every region is a boolean (H, W) mask. The same functions work for quadratic
windows and for superpixel segments, which is what removes the old duplication.
 
All images here are single images shaped (C, H, W) as numpy arrays.
"""
 
import numpy as np
import cv2
 
 
GLOBAL_VALUE_STRATEGIES = ("constant", "mean", "min", "max", "class_mean")
STOCHASTIC_STRATEGIES   = ("shuffle", "neighbor", "external")
ALL_STRATEGIES          = GLOBAL_VALUE_STRATEGIES + STOCHASTIC_STRATEGIES
 
 
def is_stochastic(strategy):
    """Stochastic strategies need repeated samples; deterministic ones don't."""
    return strategy in STOCHASTIC_STRATEGIES
 
 
# --------------------------------------------------------------------------- #
# Deterministic strategies: one per-channel value computed once per image.
# --------------------------------------------------------------------------- #
 
def compute_global_value(image, strategy, constant=None, class_mask=None):
    """
    Per-channel replacement value for a deterministic strategy.
 
    Parameters
    ----------
    image      : (C, H, W) array
    strategy   : one of GLOBAL_VALUE_STRATEGIES
    constant   : scalar or per-channel sequence, required for 'constant'
    class_mask : (H, W) boolean/0-1 mask, required for 'class_mean'
                 (the class whose mean you want to fill in)
 
    Returns
    -------
    (C,) array of replacement values, one per channel.
    """
    channels = image.shape[0]
 
    if strategy == "constant":
        if constant is None:
            raise ValueError("strategy 'constant' requires `constant`.")
        if np.isscalar(constant):
            return np.full(channels, constant, dtype=image.dtype)
        return np.asarray(constant, dtype=image.dtype)
 
    if strategy == "mean":
        return image.mean(axis=(1, 2))
    if strategy == "min":
        return image.min(axis=(1, 2))
    if strategy == "max":
        return image.max(axis=(1, 2))
 
    if strategy == "class_mean":
        if class_mask is None:
            raise ValueError("strategy 'class_mean' requires `class_mask`.")
        m = class_mask.astype(bool)
        if m.sum() == 0:
            return np.zeros(channels, dtype=image.dtype)
        return image[:, m].mean(axis=1)
 
    raise ValueError(f"'{strategy}' is not a deterministic global-value strategy.")
 
 
# --------------------------------------------------------------------------- #
# Helpers for the stochastic strategies.
# --------------------------------------------------------------------------- #
 
def _margin_mask(region_mask, margin_size):
    """
    Ring of `margin_size` pixels surrounding the region, excluding the region.
    """
    k = 2 * margin_size + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    dilated = cv2.dilate(region_mask.astype(np.uint8), kernel)
    return (dilated > 0) & ~region_mask
 
 
def _neighbor_buffer_stats(image, region_mask, margin_size):
    """Per-channel (mean, std) of the margin ring around one region."""
    margin = _margin_mask(region_mask, margin_size)
    buffer_values = image[:, margin]                 # (C, n_margin_pixels)
    channels = image.shape[0]
    if buffer_values.shape[1] == 0:
        return np.zeros(channels), np.zeros(channels)
    return buffer_values.mean(axis=1), buffer_values.std(axis=1)
 
 
def precompute_neighbor_stats(image, region_masks, margin_size):
    """
    Compute the margin (mean, std) for every region ONCE.
    """
    return [_neighbor_buffer_stats(image, mask, margin_size) for mask in region_masks]
 
 
def choose_source_image(external_images, exclude_idx, rng):
    """Pick one image (other than `exclude_idx`) to draw replacement patches from."""
    candidates = [i for i in range(len(external_images)) if i != exclude_idx]
    chosen = int(rng.choice(candidates))
    return external_images[chosen]
 
 
def _substitute_external(image, region_mask, source_image, rng):
    """
    Replace the region with a same-shaped patch from a random location in
    `source_image`.
    """
    out = image.copy()
    ys, xs = np.where(region_mask)
    if ys.size == 0:
        return out
 
    y0, x0 = ys.min(), xs.min()
    height = ys.max() - y0 + 1
    width = xs.max() - x0 + 1
 
    max_y = source_image.shape[1] - height
    max_x = source_image.shape[2] - width
    if max_y < 0 or max_x < 0:
        return out  # region bigger than the source image; leave unchanged
 
    ry = int(rng.integers(0, max_y + 1))
    rx = int(rng.integers(0, max_x + 1))
    patch = source_image[:, ry:ry + height, rx:rx + width]   # (C, h, w)
 
    out[:, region_mask] = patch[:, ys - y0, xs - x0]
    return out
 
 
# --------------------------------------------------------------------------- #
# Unified per-region perturbation.
# --------------------------------------------------------------------------- #
 
def perturb_region(image, region_mask, strategy, *,
                   global_value=None, rng=None,
                   margin_size=None, source_image=None, neighbor_stats=None):
    """
    Return a copy of `image` with `region_mask` perturbed by `strategy`.
 
    Parameters
    ----------
    image        : (C, H, W) array
    region_mask  : (H, W) boolean mask of the region to perturb
    strategy     : one of ALL_STRATEGIES
    global_value : (C,) array from compute_global_value(); required for the
                   deterministic strategies
    rng          : numpy Generator; required for the stochastic strategies
    margin_size  : int; required for 'neighbor' when neighbor_stats is not given
    source_image : (C, H, W) array; required for 'external'
                   (use choose_source_image() once per sample)
    neighbor_stats : optional (means (C,), stds (C,)) for this region from
                   precompute_neighbor_stats(); avoids recomputing the margin
                   every sample for 'neighbor'
    """
    out = image.copy()
    channels = image.shape[0]
 
    if strategy in GLOBAL_VALUE_STRATEGIES:
        if global_value is None:
            raise ValueError(f"strategy '{strategy}' requires `global_value`.")
        for c in range(channels):
            out[c][region_mask] = global_value[c]
 
    elif strategy == "shuffle":
        for c in range(channels):
            values = out[c][region_mask]
            rng.shuffle(values)
            out[c][region_mask] = values
 
    elif strategy == "neighbor":
        if neighbor_stats is not None:
            means, stds = neighbor_stats
        else:
            if margin_size is None:
                raise ValueError("strategy 'neighbor' requires `margin_size` or `neighbor_stats`.")
            means, stds = _neighbor_buffer_stats(image, region_mask, margin_size)
        for c in range(channels):
            out[c][region_mask] = rng.normal(means[c], stds[c])
 
    elif strategy == "external":
        if source_image is None:
            raise ValueError("strategy 'external' requires `source_image`.")
        out = _substitute_external(image, region_mask, source_image, rng)
 
    else:
        raise ValueError(f"Unknown strategy '{strategy}'.")
 
    return out