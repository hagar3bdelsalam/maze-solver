from skimage.morphology import skeletonize
import numpy as np
import matplotlib.pyplot as plt

from src.preprocessing.morphology import morphological_dilate

class Node:
    def __init__(self, name, x, y):
        self.name = name
        self.position = (x, y)
        self.neighbors = []

    def add_neighbor(self, node, distance=1):
        self.neighbors.append((node, distance))

    def get_neighbors(self):
        return self.neighbors

def cell_segmentation(skeleton_img, cell_size=9):
    h, w = skeleton_img.shape
    grid_h = h // cell_size
    grid_w = w // cell_size
    
    grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
    
    for i in range(grid_h):
        for j in range(grid_w):
            cell = skeleton_img[i*cell_size:(i+1)*cell_size, 
                               j*cell_size:(j+1)*cell_size]
            if np.sum(cell > 0) > 0:
                grid[i, j] = 1
    return grid

def detect_nodes(grid):
    node_list = []
    node_positions = {}
    node_counter = 0
    h, w = grid.shape

    for i in range(h):
        for j in range(w):
            if grid[i, j] == 1:
                neighbors = []
                if i > 0 and grid[i-1, j] == 1:
                    neighbors.append('U')
                if i+1 < h and grid[i+1, j] == 1:
                    neighbors.append('D')
                if j > 0 and grid[i, j-1] == 1:
                    neighbors.append('L')
                if j+1 < w and grid[i, j+1] == 1:
                    neighbors.append('R')
                
                is_node = False
                if len(neighbors) >= 3 or len(neighbors) == 1:
                    is_node = True
                elif len(neighbors) == 2:
                    if (neighbors[0] == 'U' and neighbors[1] == 'D') or (neighbors[0] == 'L' and neighbors[1] == 'R') or \
                        (neighbors[0] == 'D' and neighbors[1] == 'U') or (neighbors[0] == 'R' and neighbors[1] == 'L'):
                        is_node = False
                    else:
                        is_node = True
                
                if is_node:
                    node = Node(node_counter, x=j, y=i)
                    node_list.append(node)
                    node_positions[(i, j)] = node_counter
                    node_counter += 1

    return node_list, node_positions

def extract_edges_and_build_graph(grid, node_list, node_positions):
    h, w = grid.shape
    
    # explore all 4 directions
    for node in node_list:
        y, x = node.position[1], node.position[0]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for dr, dc in directions:
            r, c = y + dr, x + dc
            
            # Check if there's a path in this direction
            if 0 <= r < h and 0 <= c < w and grid[r, c] == 1:
                # Follow the path until we hit another node
                distance = 1
                prev_r, prev_c = y, x
                
                while True:
                    if (r, c) in node_positions and (r, c) != (y, x): # Check if we've reached another node
                        neighbor_idx = node_positions[(r, c)]
                        neighbor_node = node_list[neighbor_idx]
                        node.add_neighbor(neighbor_node, distance)
                        break
                    
                    # Find next step along the path
                    found_next = False
                    for next_dr, next_dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        next_r, next_c = r + next_dr, c + next_dc
                        
                        if (next_r, next_c) == (prev_r, prev_c):
                            continue
                        
                        if (0 <= next_r < h and 0 <= next_c < w and 
                            grid[next_r, next_c] == 1):
                            prev_r, prev_c = r, c
                            r, c = next_r, next_c
                            distance += 1
                            found_next = True
                            break
                    
                    if not found_next:
                        break

    plt.imshow(grid, cmap='gray')
    for node in node_list:
        y, x = node.position[1], node.position[0]
        plt.scatter(x, y, c='red', s=10)
        for neighbor, weight in node.neighbors:
            # neighbor is an ID (int) because node_positions stores ints
            if isinstance(neighbor, int) and neighbor < len(node_list):
                 n_node = node_list[neighbor]
                 ny, nx = n_node.position[1], n_node.position[0]
                 plt.plot([x, nx], [y, ny], 'g-', linewidth=1)
            elif hasattr(neighbor, 'position'):
                 ny, nx = neighbor.position[1], neighbor.position[0]
                 plt.plot([x, nx], [y, ny], 'g-', linewidth=1)
    plt.title("Graph Representation")
    plt.show()

    return node_list



def structure_extraction_pipeline(img):
    skeleton = skeletonize(img)
    grid = cell_segmentation(skeleton)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(skeleton, cmap='gray')
    axes[1].set_title("Skeleton")
    axes[1].axis("off")

    axes[2].imshow(grid, cmap='gray')
    axes[2].set_title("Grid")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()
    node_list, node_positions = detect_nodes(grid)
    node_list = extract_edges_and_build_graph(grid, node_list, node_positions)
    return skeleton, grid, node_list, node_positions
