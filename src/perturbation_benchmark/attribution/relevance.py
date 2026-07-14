"""
Relevance-map assembly for perturbation-based XAI.
 
Takes the per-region scores produced by perturbation.perturb_image() and turns
them into a full-resolution (H, W) relevance map:
 
    1. average the scores over samples (matters for the stochastic strategies),
    2. assemble into an image:
         - quadratic, non-overlapping (stride == window_size):
               nearest-neighbour upsampling -> blocky map, one value per window
         - quadratic, overlapping (stride < window_size):
               linear interpolation between window-grid scores -> smooth map
         - superpixel:
               each segment is filled with its own score
 
Positive relevance = perturbing that region lowered the attribution-class
probability over the rest of the attribution area (the region was supporting
the prediction). Negative = the region was working against the prediction.
"""
 
import numpy as np
import cv2
 
 
def _quadratic_map(avg_scores, layout):
    """
    Assemble a quadratic-window relevance map.
    Windows were generated column-major (outer loop over columns, inner over
    rows), so region k corresponds to (col_idx = k // n_rows, row_idx = k % n_rows).
    """
    n_rows, n_cols = layout["grid_shape"]
    height, width = layout["image_shape"]
 
    grid = avg_scores.reshape(n_cols, n_rows).T 
    grid = grid.astype(np.float32)
 
    if layout["stride"] == layout["window_size"]:
        interpolation = cv2.INTER_NEAREST
    else:
        interpolation = cv2.INTER_LINEAR
 
    relevance_map = cv2.resize(grid, (width, height), interpolation=interpolation)
    return relevance_map
 
 
def _superpixel_map(avg_scores, layout):
    """
    Assemble a superpixel relevance map: every pixel of a segment gets that
    segment's score. Segment order matches the score order.
    """
    segments = layout["segments"]
    height, width = layout["image_shape"]
    labels = np.unique(segments)
 
    relevance_map = np.zeros((height, width), dtype=float)
    for score, label in zip(avg_scores, labels):
        relevance_map[segments == label] = score
    return relevance_map
 

def build_relevance_map(scores, layout):
    """
    Build the full-resolution (H, W) relevance map.
 
    Parameters
    ----------
    scores : (n_samples, n_regions) array from perturb_image()
    layout : the layout dict from perturb_image()
 
    Returns
    -------
    (H, W) relevance map.
    """
    avg_scores = scores.mean(axis=0)                     # average over samples
 
    if layout["patch"] == "quadratic":
        return _quadratic_map(avg_scores, layout)
    elif layout["patch"] == "superpixel":
        return _superpixel_map(avg_scores, layout)
    else:
        raise ValueError(f"Unknown patch type '{layout['patch']}'.")
 
 
def symmetric_range(relevance_map):
    """
    Convenience for plotting: the symmetric color limit so that 0 maps to the
    centre of a diverging colormap (e.g. vmin=-r, vmax=+r with cmap='RdBu').
    """
    return max(abs(relevance_map.min()), abs(relevance_map.max()))