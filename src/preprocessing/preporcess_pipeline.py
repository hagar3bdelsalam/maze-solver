import numpy as np
from skimage.color import rgb2gray

from .histogram import histogram_equalization
from .filters import median_filter
from .thresholding import otsu_threshold
from .morphology import morphological_erode, morphological_dilate
from .localization import localize_maze
from .remove_background import remove_background
from .detect_endpoints import detect_endpoints
from .remove_illumination import remove_illumination
from .clean_borders import clean_borders

import matplotlib.pyplot as plt


def preprocess_pipeline(img):
    print("Converting to grayscale...")
    gray = rgb2gray(img)

    print("Removing illumination...")
    normalized = remove_illumination(gray)

    print("Median filtering...")
    denoised = median_filter(normalized, (3, 3))

    print("Applying Otsu thresholding...")
    threshold = otsu_threshold(denoised)
    binary = (denoised > threshold).astype(np.uint8)

    print("Cleaning borders")
    binary_clean = clean_borders(binary)

    print("Applying morphology operations...")
    eroded = morphological_erode(binary_clean, 5)
    opened = morphological_dilate(eroded, 5)

    print("Removing background...")
    masked, wall_skeleton, bounds = remove_background(opened)

    print("Applying morphology operations...")
    masked = morphological_erode(masked, 11)

    start, end = detect_endpoints(wall_skeleton, bounds)
    fig, axes = plt.subplots(1, 6, figsize=(18, 6))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(denoised, cmap="gray")
    axes[1].set_title("denoised")
    axes[1].axis("off")

    axes[2].imshow(binary, cmap="gray")
    axes[2].set_title("binary")
    axes[2].axis("off")

    axes[3].imshow(eroded, cmap="gray")
    axes[3].set_title("dilated")
    axes[3].axis("off")

    axes[4].imshow(opened, cmap="gray")
    axes[4].set_title("closed")
    axes[4].axis("off")

    axes[5].imshow(masked, cmap="gray")
    axes[5].set_title("final_binary")
    axes[5].axis("off")

    axes[5].imshow(wall_skeleton, cmap="gray")
    axes[5].set_title("wall skeleton")
    axes[5].axis("off")

    plt.tight_layout()
    plt.show()

    return masked, start, end
