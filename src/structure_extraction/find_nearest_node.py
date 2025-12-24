import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage.morphology import skeletonize
import importlib

def find_nearest_node(start_pixel, node_list, cell_size):
    px, py = start_pixel
    min_dist = float("inf")
    nearest_node = None

    for node in node_list:
        gx, gy = node.position  # grid coordinates
        node_px = gx * cell_size + cell_size // 2
        node_py = gy * cell_size + cell_size // 2

        dist = np.sqrt((px - node_px)**2 + (py - node_py)**2)

        if dist < min_dist:
            min_dist = dist
            nearest_node = node

    return nearest_node


def map_endpoints_to_graph(start_node_pixel, end_node_pixel, node_list, cell_size):
    graph_start = find_nearest_node(start_node_pixel, node_list, cell_size)
    graph_end = find_nearest_node(end_node_pixel, node_list, cell_size)

    if graph_start is None or graph_end is None:
        raise ValueError("Failed to map endpoints to graph nodes")

    return graph_start, graph_end