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


def preprocess_pipeline(path):
    validate_image(path)

    print("Reading image...")
    img = io.imread(path)

    print("Converting to grayscale...")
    gray = rgb2gray(img)

    print("Histogram equalization...")
    equalized = histogram_equalization(gray)

    print("Median filtering...")
    denoised = median_filter(equalized, (3, 3))

    print("Applying Otsu thresholding...")
    threshold = otsu_threshold(denoised)
    binary = (denoised > threshold).astype(np.uint8)

    print("Applying morphology operations...")
    eroded = morphological_erode(binary)
    final = morphological_dilate(eroded)

    return gray, equalized, denoised, binary, final


if __name__ == "__main__":
    image_path = "samples/maze1.jpeg"

    try:
        gray, equalized, denoised, binary, final = preprocess_pipeline(image_path)

        titles = [
            "Grayscale",
            "Histogram Equalized",
            "Median Filtered",
            "Binary (Otsu)",
            "Final (Erode + Dilate)",
        ]

        show_images([gray, equalized, denoised, binary, final], titles)

    except Exception as e:
        print("ERROR:", e)
