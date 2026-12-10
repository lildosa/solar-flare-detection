"""PIL (Polarity Inversion Line) mask extraction from solar magnetograms.

The PIL is the boundary where positive and negative magnetic field regions meet.
In solar flare prediction, high-gradient PILs are strongly correlated with flaring activity.
"""

from typing import Union
import numpy as np
import torch


def extract_pil_mask_numpy(
    magnetogram: np.ndarray,
    threshold: float = 100.0,
    kernel_size: int = 5,
) -> np.ndarray:
    """Extract a soft Polarity Inversion Line (PIL) mask from a 2D magnetogram.

    Args:
        magnetogram: 2D array of magnetic field values (e.g., Bz or Br in Gauss).
        threshold: Magnetic field threshold (Gauss) for significant flux regions.
        kernel_size: Neighborhood size for identifying proximity between +/- flux.

    Returns:
        A 2D array of shape magnetogram.shape with values in [0, 1].
    """
    if magnetogram.ndim != 2:
        raise ValueError(f"Expected 2D magnetogram, got shape {magnetogram.shape}")

    # Identify strong positive and strong negative magnetic flux
    pos_mask = (magnetogram > threshold).astype(np.float32)
    neg_mask = (magnetogram < -threshold).astype(np.float32)

    # Simple spatial dilation / convolution using uniform kernel
    pad = kernel_size // 2
    padded_pos = np.pad(pos_mask, pad, mode="constant", constant_values=0)
    padded_neg = np.pad(neg_mask, pad, mode="constant", constant_values=0)

    # 2D moving box filter
    h, w = magnetogram.shape
    # If scipy is available, we could use uniform_filter, but numpy sliding window / sum is self-contained
    from scipy.ndimage import uniform_filter

    pos_density = uniform_filter(pos_mask, size=kernel_size)
    neg_density = uniform_filter(neg_mask, size=kernel_size)

    # PIL occurs where both positive and negative flux are in close proximity
    pil_score = pos_density * neg_density
    max_val = np.max(pil_score)
    if max_val > 0:
        pil_mask = pil_score / max_val
    else:
        pil_mask = np.zeros_like(magnetogram, dtype=np.float32)

    return pil_mask.astype(np.float32)


def extract_pil_mask(
    magnetogram: Union[np.ndarray, torch.Tensor],
    threshold: float = 100.0,
    kernel_size: int = 5,
) -> Union[np.ndarray, torch.Tensor]:
    """Compute PIL mask from numpy array or torch tensor."""
    if isinstance(magnetogram, torch.Tensor):
        device = magnetogram.device
        orig_shape = magnetogram.shape
        # Expect either (H, W), (1, H, W) or (B, 1, H, W)
        arr = magnetogram.detach().cpu().numpy()
        if arr.ndim == 2:
            mask = extract_pil_mask_numpy(arr, threshold, kernel_size)
            return torch.from_numpy(mask).to(device=device, dtype=torch.float32)
        elif arr.ndim == 3:
            # (C, H, W)
            masks = [extract_pil_mask_numpy(arr[c], threshold, kernel_size) for c in range(arr.shape[0])]
            return torch.from_numpy(np.stack(masks, axis=0)).to(device=device, dtype=torch.float32)
        elif arr.ndim == 4:
            # (B, C, H, W)
            b, c, h, w = arr.shape
            out = np.zeros((b, c, h, w), dtype=np.float32)
            for bi in range(b):
                for ci in range(c):
                    out[bi, ci] = extract_pil_mask_numpy(arr[bi, ci], threshold, kernel_size)
            return torch.from_numpy(out).to(device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported tensor shape {orig_shape}")
    else:
        return extract_pil_mask_numpy(magnetogram, threshold, kernel_size)
