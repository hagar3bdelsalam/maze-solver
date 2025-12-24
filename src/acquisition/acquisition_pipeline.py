import skimage.io as io

from .validate_image import validate_image
from ..preprocessing.extract_paper import correct_perspective


def acquisition_pipeline(path, is_camera_capture):
    validate_image(path)

    print("Reading image...")
    img = io.imread(path)


    if is_camera_capture:
        print("Correcting perspective...")
        img = correct_perspective(img)

    return img
