import numpy as np

# Erosion shrinks foreground regions (True / 1 pixels) after thresholding

def morphological_erode(binary_image, window_size=3):
    pad = window_size // 2
    padded_img = np.pad(binary_image, pad, mode="constant", constant_values=1)
    result = np.zeros_like(binary_image, dtype=bool)

    for i in range(binary_image.shape[0]):
        for j in range(binary_image.shape[1]):
            region = padded_img[i : i + window_size, j : j + window_size]
            result[i, j] = np.all(region)

    return result

def morphological_dilate(binary_image, window_size=3):
    pad = window_size // 2
    padded_img = np.pad(binary_image, pad, mode="constant", constant_values=0)
    result = np.zeros_like(binary_image, dtype=bool)

    for i in range(binary_image.shape[0]):
        for j in range(binary_image.shape[1]):
            region = padded_img[i : i + window_size, j : j + window_size]
            result[i, j] = np.any(region)
    return result
