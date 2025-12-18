import numpy as np
from skimage.color import rgb2gray

from .histogram import histogram_equalization
from .filters import median_filter
from .thresholding import otsu_threshold
from .morphology import morphological_erode, morphological_dilate
from .localization import localize_maze


def preprocess_pipeline(img):
    print("Converting to grayscale...")
    gray = rgb2gray(img)

    print("Histogram equalization...")
    equalized = histogram_equalization(gray)

    print("Median filtering...")
    denoised = median_filter(equalized, (3, 3))

    print("Localizing maze...")
    localized = localize_maze(denoised)

    print("Applying Otsu thresholding...")
    threshold = otsu_threshold(localized)
    binary = (denoised > threshold).astype(np.uint8)

    print("Applying morphology operations...")
    dilated = morphological_dilate(binary, 7)
    final_binary = morphological_erode(dilated, 7)

    return final_binary
