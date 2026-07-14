"""
Region generators for perturbation-based xAI.
 
A "region" is a single area of the input that gets perturbed together.
Two kinds are supported:
 
    - quadratic : a square sliding window (non-overlapping when stride == window_size,
                  overlapping when stride < window_size)
    - superpixel: SLIC segments, where each segment is one region
 
Both generators return a list of boolean masks of shape (H, W). The core
occlusion loop treats every region the same way: image[:, mask] = replacement.
The quadratic generator additionally returns the low-resolution grid shape,
which the relevance-map assembly needs to upsample the per-window scores.
"""
 
import numpy as np
from skimage.segmentation import slic
 
 
def _window_starts(length, window_size, stride):
    """
    Start coordinates of the sliding window along one axis.
    """
    starts = list(range(0, length - window_size + 1, stride))
    if starts[-1] + window_size < length:
        starts.append(length - window_size)
    return starts
 
 
def quadratic_regions(height, width, window_size, stride):
    """
    Generate square sliding-window regions.
 
    Returns
    -------
    masks : list of (H, W) bool arrays, one per window position
    grid_shape : (n_rows, n_cols) of the low-res score grid
 
    Ordering note: positions are generated column-major (outer loop over columns,
    inner loop over rows).
    """
    row_starts = _window_starts(height, window_size, stride)
    col_starts = _window_starts(width, window_size, stride)
 
    masks = []
    for col in col_starts:
        for row in row_starts:
            mask = np.zeros((height, width), dtype=bool)
            mask[row:row + window_size, col:col + window_size] = True
            masks.append(mask)
 
    grid_shape = (len(row_starts), len(col_starts))
    return masks, grid_shape
 
 
def superpixel_regions(image_chw, n_segments, compactness, sigma):
    """
    Generate SLIC superpixel regions.
 
    Parameters
    ----------
    image_chw : (C, H, W) numpy array (a single image)
    n_segments, compactness, sigma : SLIC parameters
 
    Returns
    -------
    masks : list of (H, W) bool arrays, one per segment
    segments : (H, W) int array of SLIC labels (kept for plotting / assembly)
    """
    image_hwc = np.transpose(image_chw, (1, 2, 0))
    segments = slic(image_hwc, n_segments=n_segments, compactness=compactness, sigma=sigma, channel_axis=2)
 
    masks = [segments == label for label in np.unique(segments)]
    return masks, segments
 
 
# Preset SLIC configurations
SUPERPIXEL_PRESETS = {
    "large":  dict(n_segments=16,   compactness=0.4, sigma=3),
    "medium": dict(n_segments=500,  compactness=0.1, sigma=2),
    "small":  dict(n_segments=2400, compactness=0.1, sigma=2),
}