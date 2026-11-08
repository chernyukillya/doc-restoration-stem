import numpy as np


def _compute_tile_lut(tile: np.ndarray, clip_limit: float) -> np.ndarray:
    hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
    total_pixels = tile.size

    if total_pixels == 0:
        return np.arange(256, dtype=np.float64)

    actual_limit = max(1.0, clip_limit * (total_pixels / 256.0))
    excess = np.sum(np.maximum(hist - actual_limit, 0.0))
    clipped = np.minimum(hist, actual_limit)

    clipped += excess / 256.0

    cdf = np.cumsum(clipped)
    cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0.0
    denom = max(total_pixels - cdf_min, 1.0)
    lut = np.clip(((cdf - cdf_min) / denom) * 255.0, 0.0, 255.0)
    return lut


def clahe(
    image: np.ndarray,
    grid_size: tuple[int, int] = (8, 8),
    clip_limit: float = 2.5,
) -> np.ndarray:
    height, width = image.shape
    grid_y = max(1, min(grid_size[0], height))
    grid_x = max(1, min(grid_size[1], width))

    y_edges = np.linspace(0, height, grid_y + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_x + 1, dtype=int)

    luts = np.zeros((grid_y, grid_x, 256), dtype=np.float64)
    y_centers = np.zeros(grid_y, dtype=np.float64)
    x_centers = np.zeros(grid_x, dtype=np.float64)

    for ty in range(grid_y):
        y0, y1 = y_edges[ty], y_edges[ty + 1]
        y_centers[ty] = (y0 + y1 - 1) / 2.0
        for tx in range(grid_x):
            x0, x1 = x_edges[tx], x_edges[tx + 1]
            x_centers[tx] = (x0 + x1 - 1) / 2.0
            luts[ty, tx] = _compute_tile_lut(image[y0:y1, x0:x1], clip_limit)

    if grid_y == 1 and grid_x == 1:
        return np.rint(luts[0, 0][image]).astype(np.uint8)

    ys = np.arange(height, dtype=np.float64)
    xs = np.arange(width, dtype=np.float64)

    iy2 = np.clip(np.searchsorted(y_centers, ys), 1, grid_y - 1) if grid_y > 1 else np.zeros(height, dtype=int)
    iy1 = np.maximum(iy2 - 1, 0)
    ix2 = np.clip(np.searchsorted(x_centers, xs), 1, grid_x - 1) if grid_x > 1 else np.zeros(width, dtype=int)
    ix1 = np.maximum(ix2 - 1, 0)

    dy = np.where(
        y_centers[iy2] != y_centers[iy1],
        np.clip((ys - y_centers[iy1]) / np.where(y_centers[iy2] != y_centers[iy1], y_centers[iy2] - y_centers[iy1], 1.0), 0.0, 1.0),
        0.0,
    )[:, None]
    dx = np.where(
        x_centers[ix2] != x_centers[ix1],
        np.clip((xs - x_centers[ix1]) / np.where(x_centers[ix2] != x_centers[ix1], x_centers[ix2] - x_centers[ix1], 1.0), 0.0, 1.0),
        0.0,
    )[None, :]

    q11 = luts[iy1[:, None], ix1[None, :], image]
    q12 = luts[iy1[:, None], ix2[None, :], image]
    q21 = luts[iy2[:, None], ix1[None, :], image]
    q22 = luts[iy2[:, None], ix2[None, :], image]

    top = q11 * (1.0 - dx) + q12 * dx
    bottom = q21 * (1.0 - dx) + q22 * dx
    result = top * (1.0 - dy) + bottom * dy

    return np.clip(np.rint(result), 0, 255).astype(np.uint8)