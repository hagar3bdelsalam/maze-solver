import numpy as np

def median_filter(image, window):
    edgex = window[0] // 2  # window width
    edgey = window[1] // 2  # window height
    height, width = image.shape
    output_image = np.zeros((height, width))
    for x in range(edgex, width - edgex):
        for y in range(edgey, height - edgey):
            colorArray = np.zeros((window[1], window[0]))
            for fx in range(0, window[0]):
                for fy in range(0, window[1]):
                    colorArray[fy][fx] = image[y + fy - edgey][x + fx - edgex]
            sortedArray = np.sort(colorArray, axis=None)
            output_image[y][x] = sortedArray[(window[0] * window[1]) // 2]
    return output_image
