import matplotlib.pyplot as plt
import numpy as np
import skimage.io as io
from skimage.color import rgb2gray

from src.utils.show import show_images

from src.acquisition.acquisition_pipeline import acquisition_pipeline
from src.preprocessing.preporcess_pipeline import preprocess_pipeline
from src.structure_extraction.sturcture_extraction_pipeline import (
    structure_extraction_pipeline,
)


def main_pipeline(path):
    img = acquisition_pipeline(path)
    preprocessed = preprocess_pipeline(img)
    structure_extraction_result = structure_extraction_pipeline(preprocessed)
    return img, preprocessed, structure_extraction_result


if __name__ == "__main__":
    image_path = input("Enter the path to the image file: ").strip()
    image_path = "./samples/" + image_path

    try:
        img, preprocessed, structure_extraction_result = main_pipeline(image_path)

        titles = ["image", "Preprocessed", "Structure Extraction"]

        show_images(
            [img, preprocessed, structure_extraction_result],
            titles,
        )

    except Exception as e:
        print("ERROR:", e)
