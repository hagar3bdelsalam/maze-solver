import numpy as np


def histogram_equalization(image):
    image = (image * 255).astype(np.uint8)
    height, width = image.shape[:2]

    hist, _ = np.histogram(image, bins=256, range=(0, 255))
    H = np.zeros(256)
    mp = {}
    for i in range(256):
        H[i] = (H[i - 1] if i > 0 else 0) + (hist[i] / (width * height))
        mp[i] = round(255 * H[i])

    equalized = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            equalized[i][j] = mp[int(image[i][j])]

    return equalized
