import numpy as np

from skimage.morphology import skeletonize


def remove_background(binary):
    inverted = binary == 0
    wall_skeleton = skeletonize(inverted)

    rows, cols = wall_skeleton.shape

    top = next(r for r in range(rows) if wall_skeleton[r].any())

    bottom = next(r for r in range(rows - 1, -1, -1) if wall_skeleton[r].any())

    left = next(c for c in range(cols) if wall_skeleton[:, c].any())

    right = next(c for c in range(cols - 1, -1, -1) if wall_skeleton[:, c].any())

    masked = np.zeros_like(binary)
    masked[top : bottom + 1, left : right + 1] = binary[
        top : bottom + 1, left : right + 1
    ]

    bounds = (top, bottom, left, right)

    return masked, wall_skeleton, bounds