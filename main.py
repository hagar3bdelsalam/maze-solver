import matplotlib.pyplot as plt
import numpy as np
import skimage.io as io
from skimage.color import rgb2gray

from src.utils.show import show_images

from src.acquisition.validate_image import validate_image

from src.preprocessing.histogram import histogram_equalization
from src.preprocessing.filters import median_filter
from src.preprocessing.thresholding import otsu_threshold
from src.preprocessing.morphology import morphological_erode, morphological_dilate
from src.preprocessing.localization import localize_maze

from skimage.morphology import skeletonize


def preprocess_pipeline(path):
    validate_image(path)

    # ===== Image Acquisition ===== #

    print("Reading image...")
    img = io.imread(path)

    # ===== Preprocessing ===== #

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

    # ===== MAZE STRUCTURE EXTRACTION ===== #
    print("Skeletonizing maze...")
    inverted = final_binary == 0
    skeleton = skeletonize(inverted)

    return gray, equalized, denoised, localized, binary, final_binary, skeleton


if __name__ == "__main__":
    image_path = input("Enter the path to the image file: ").strip()
    image_path = "./samples/" + image_path

    try:
        gray, equalized, denoised, localized, binary, final_binary, skeleton = (
            preprocess_pipeline(image_path)
        )

        titles = [
            "Grayscale",
            "Histogram Equalized",
            "Median Filtered",
            "Localized",
            "Binary (Otsu)",
            "Final (Erode + Dilate)",
            "Skeleton",
        ]

        show_images(
            [gray, equalized, denoised, localized, binary, final_binary, skeleton],
            titles,
        )

    except Exception as e:
        print("ERROR:", e)
