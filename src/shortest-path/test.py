import matplotlib.pyplot as plt
from AStar import find_optimal_path , Node 

def visualize_maze_test(nodes, path=None):
    """
    Visualizes the graph structure and highlights the optimal path.
    """
    plt.figure(figsize=(8, 8))
    
    # 1. Draw all edges (connections) first
    for node in nodes:
        for neighbor in node.neighbors:
            x_values = [node.position[0], neighbor.position[0]]
            y_values = [node.position[1], neighbor.position[1]]
            plt.plot(x_values, y_values, 'gray', linestyle='--', alpha=0.5)

    # 2. Draw all nodes
    for node in nodes:
        plt.scatter(node.position[0], node.position[1], color='blue', s=100)
        plt.text(node.position[0] + 0.1, node.position[1] + 0.1, node.name)

    # 3. If a path exists, draw it in bright green
    if path:
        path_x = [node.position[0] for node in path]
        path_y = [node.position[1] for node in path]
        plt.plot(path_x, path_y, color='green', linewidth=3, label='Optimal Path')
        plt.legend()

    plt.title("Maze Graph Test Case")
    plt.xlabel("X (Pixels)")
    plt.ylabel("Y (Pixels)")
    plt.gca().invert_yaxis() # Invert to match image pixel coordinates
    plt.grid(True)
    plt.show()



def run_test_case():
    # --- 1. Create Nodes (Grid 4x4) ---
    # format: Node(name, x, y)
    A = Node("Start", 0, 0)
    B = Node("B", 1, 0)
    C = Node("C", 2, 0)
    D = Node("D", 3, 0)
    
    E = Node("E", 0, 1)
    F = Node("F", 1, 1)
    G = Node("G", 2, 1)
    H = Node("H", 3, 1)
    
    I = Node("I", 0, 2)
    J = Node("J", 1, 2)
    K = Node("K", 2, 2)
    L = Node("L", 3, 2)
    
    M = Node("M", 0, 3)
    N = Node("N", 1, 3)
    O = Node("O", 2, 3)
    P = Node("Goal", 3, 3)

    # --- 2. Define Neighbors (Selective Adjacency List) ---
    # This manually mimics 'Maze Structure Extraction' results [cite: 22, 26, 43]
    
    # Row 0
    A.neighbors = [B, E]
    B.neighbors = [A, C]
    C.neighbors = [B, D, G]
    D.neighbors = [C] # Dead end
    
    # Row 1
    E.neighbors = [A, I] # F is blocked (a wall)
    F.neighbors = []     # Isolated node (wall)
    G.neighbors = [C, K, H]
    H.neighbors = [G, L]
    
    # Row 2
    I.neighbors = [E, J]
    J.neighbors = [I, K, N]
    K.neighbors = [G, J] # L is blocked from K
    L.neighbors = [H, P] # Connects to Goal
    
    # Row 3
    M.neighbors = [I, N]
    N.neighbors = [J, M, O]
    O.neighbors = [N] # Dead end
    P.neighbors = [L] # Goal

    all_nodes = [A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P]

    # --- 3. Run and Visualize ---
    print("Step 1: Visualizing Enlarged Graph Structure (Adjacency List Check)...")
    visualize_maze_test(all_nodes)

    print("Step 2: Running A* Pathfinding...")
    optimal_path = find_optimal_path(A, P)

    if optimal_path:
        print(f"Path Found: {' -> '.join([n.name for n in optimal_path])}")
        # Overlay the path on the graph as per proposal visualization method [cite: 36, 48]
        visualize_maze_test(all_nodes, path=optimal_path)
    else:
        print("No path found!")



if __name__ == "__main__":
    run_test_case()