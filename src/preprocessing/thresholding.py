import numpy as np

from skimage.filters import threshold_otsu
# forground 1 
# background 0

def otsu_threshold(image):
    # bins_num = 256

    # hist, bin_edges = np.histogram(image, bins=bins_num)

    # bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # weight1 = np.cumsum(hist)
    # weight2 = np.cumsum(hist[::-1])[::-1]

    # mean1 = np.cumsum(hist * bin_mids) / weight1
    # mean2 = (np.cumsum((hist * bin_mids)[::-1]) / weight2[::-1])[::-1]

    # inter_class_variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2

    # index_of_max_val = np.argmax(inter_class_variance)
    # threshold = bin_mids[:-1][index_of_max_val]
    threshold = threshold_otsu(image)

    return threshold