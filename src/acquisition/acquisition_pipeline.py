import skimage.io as io

from .validate_image import validate_image

def acquisition_pipeline(path):
    validate_image(path)

    print("Reading image...")
    img = io.imread(path)

    return img
