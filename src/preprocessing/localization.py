import numpy as np
from skimage.feature import canny
from skimage.measure import find_contours


def localize_maze(image):
    # Edge detection
    edges = canny(image, sigma=2.0)

    # Find contours
    contours = find_contours(edges, level=0.8)

    if not contours:
        return image

    # Find largest contour by bounding box area
    max_area = 0
    best_bbox = None

    for contour in contours:
        rows = contour[:, 0]
        cols = contour[:, 1]

        min_r, max_r = int(rows.min()), int(rows.max())
        min_c, max_c = int(cols.min()), int(cols.max())

        area = (max_r - min_r) * (max_c - min_c)

        if area > max_area and area > 5000:
            max_area = area
            best_bbox = (min_r, max_r, min_c, max_c)

    # Crop ROI
    if best_bbox is not None:
        min_r, max_r, min_c, max_c = best_bbox
        print(image.shape)
        print(min_r)
        print(max_r)
        print(min_c)
        print(max_c)
        return image[min_r:max_r, min_c:max_c]

    return image
