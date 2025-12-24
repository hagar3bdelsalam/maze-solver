import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage.morphology import skeletonize
import importlib

from src.acquisition.acquisition_pipeline import acquisition_pipeline
from src.preprocessing.preporcess_pipeline import preprocess_pipeline
from src.structure_extraction.sturcture_extraction_pipeline import (
    structure_extraction_pipeline,
)
from src.structure_extraction.find_nearest_node import map_endpoints_to_graph

shortest_path_module = importlib.import_module("src.shortest-path.AStar")
find_optimal_path = shortest_path_module.find_optimal_path


def visualize_solution(original_img, path, cell_size=9):
    plt.figure(figsize=(12, 12))
    plt.imshow(original_img)

    if path:
        scaled_x = [node.position[0] * cell_size + cell_size // 2 for node in path]
        scaled_y = [node.position[1] * cell_size + cell_size // 2 for node in path]
        plt.plot(scaled_x, scaled_y, color="lime", linewidth=4, label="Solution")
        plt.scatter(
            scaled_x[0],
            scaled_y[0],
            color="green",
            s=400,
            label="Start",
            zorder=10,
            edgecolors="white",
            linewidths=3,
        )
        plt.scatter(
            scaled_x[-1],
            scaled_y[-1],
            color="red",
            s=400,
            label="End",
            zorder=10,
            edgecolors="white",
            linewidths=3,
        )

    plt.title("Maze Solution", fontsize=16, fontweight="bold")
    plt.legend(fontsize=12)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def solve_maze(image_path, is_camera_capture):
    img = acquisition_pipeline(image_path, is_camera_capture)
    img = img[:, :, :3]
    masked, start, end = preprocess_pipeline(img)
    skeleton, grid, node_list, node_positions = structure_extraction_pipeline(masked)

    if start is None or end is None:
        print("Could not find start/end nodes")
        return None

    pixel_start = start.position  # (x, y)
    pixel_end = end.position

    graph_start, graph_end = map_endpoints_to_graph(
        pixel_start, pixel_end, node_list, cell_size=9
    )

    path = find_optimal_path(graph_start, graph_end)

    if path is None:
        print("No path found")
        return None

    total_distance = 0
    for i in range(len(path) - 1):
        for neighbor, dist in path[i].neighbors:
            if neighbor == path[i + 1]:
                total_distance += dist
                break

    print(f"Path found: {len(path)} nodes, distance: {total_distance}")

    visualize_solution(img, path)

    return {
        "original": img,
        "preprocessed": masked,
        "skeleton": skeleton,
        "grid": grid,
        "nodes": node_list,
        "path": path,
        "distance": total_distance,
    }


if __name__ == "__main__":
    image_path = input("Enter maze image path: ").strip()
    if not image_path.startswith("./") and not image_path.startswith("samples/"):
        image_path = "./samples/" + image_path

    val = input("Is camera capture? (y/n): ").lower()
    is_camera_capture = val in ("y", "yes", "1", "true")

    solve_maze(image_path, is_camera_capture)
