from skimage.filters import gaussian


def remove_illumination(img):
    background = gaussian(img, sigma=50)

    normalized = img - background
    normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min())

    return normalized
