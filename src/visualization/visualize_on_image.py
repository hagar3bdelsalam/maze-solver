import matplotlib.pyplot as plt


def visualize_on_image(nodes, image_path, path=None):
    img = plt.imread(image_path)
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Display the original image as the background 
    ax.imshow(img, cmap='gray')

    # Draw the Path in bright green 
    if path:
        path_x = [node.position[0] for node in path]
        path_y = [node.position[1] for node in path]
        ax.plot(path_x, path_y, color='green', linewidth=5, label='Solved Path')
        
        # Mark Start and Goal clearly
        ax.scatter(path_x[0], path_y[0], color='blue', s=200, label='Start')
        ax.scatter(path_x[-1], path_y[-1], color='red', s=200, label='Exit')

    ax.set_title("Maze Solution Overlay")
    ax.legend()
    plt.show()