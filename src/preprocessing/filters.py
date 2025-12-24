import numpy as np

# Remove impulse noise (salt-and-pepper noise) and small outliers without blurring edges as much as linear filters (like mean/Gaussian).
def median_filter(image, window_size=(3, 3)):
    height, width = image.shape
    win_h, win_w = window_size
    edge_y, edge_x = win_h // 2, win_w // 2
   
    padded_img = np.pad(image, ((edge_y, edge_y), (edge_x, edge_x)), mode='edge')
    
    output_image = np.zeros_like(image)
    
    for y in range(height):
        for x in range(width):
            window = padded_img[y : y + win_h, x : x + win_w]
            
            output_image[y, x] = np.median(window)
            
    return output_image