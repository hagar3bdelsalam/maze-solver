import numpy as np
import matplotlib.pyplot as plt
from skimage import feature, morphology, measure, color
from skimage.util import img_as_float, img_as_ubyte


def detect_edges(img, sigma=2.0):
    # Convert to grayscale if RGB
    if len(img.shape) == 3:
        gray_img = color.rgb2gray(img)
    else:
        gray_img = img
    
    # Ensure float format (0-1)
    if gray_img.dtype == np.uint8:
        gray_img = img_as_float(gray_img)
    
    edges = feature.canny(
        gray_img,
        sigma=sigma,
        low_threshold=0.1,
        high_threshold=0.2
    )
    
    return (edges * 255).astype(np.uint8)


def find_contours(binary_image):
    contours = measure.find_contours(binary_image, 0.5)
    return contours


def calculate_polygon_area(points):
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def calculate_perimeter(points):
    differences = np.diff(np.vstack([points, points[0]]), axis=0)
    distances = np.sqrt(np.sum(differences**2, axis=1))
    return np.sum(distances)


def douglas_peucker(points, tolerance):

    def perpendicular_distance(point, line_start, line_end):
        """Calculate perpendicular distance from point to line segment."""
        if np.allclose(line_start, line_end):
            return np.linalg.norm(point - line_start)
        
        line_vec = line_end - line_start
        point_vec = point - line_start
        
        line_len = np.linalg.norm(line_vec)
        line_unitvec = line_vec / line_len
        projection_length = np.dot(point_vec, line_unitvec)
        
        projection_length = np.clip(projection_length, 0, line_len)
        projection = line_start + projection_length * line_unitvec
        
        return np.linalg.norm(point - projection)
    
    if len(points) < 3:
        return points
    
    # Find point with maximum distance from line segment
    dmax = 0
    index = 0
    end = len(points) - 1
    
    for i in range(1, end):
        d = perpendicular_distance(points[i], points[0], points[end])
        if d > dmax:
            index = i
            dmax = d
    
    # If max distance > tolerance, recursively simplify
    if dmax > tolerance:
        rec_results1 = douglas_peucker(points[:index+1], tolerance)
        rec_results2 = douglas_peucker(points[index:], tolerance)
        result = np.vstack([rec_results1[:-1], rec_results2])
    else:
        result = np.array([points[0], points[end]])
    
    return result


def approximate_polygon(contour, tolerance):
    # Close the contour if not already closed
    if not np.allclose(contour[0], contour[-1]):
        contour = np.vstack([contour, contour[0]])
    
    # Apply Douglas-Peucker
    simplified = douglas_peucker(contour, tolerance)
    
    # Remove duplicate closing point
    if len(simplified) > 0 and np.allclose(simplified[0], simplified[-1]):
        simplified = simplified[:-1]
    
    return simplified


def find_extreme_corners(points):
    sum_coords = points[:, 0] + points[:, 1]
    diff_coords = points[:, 0] - points[:, 1]
    
    top_left = points[np.argmin(sum_coords)]
    top_right = points[np.argmax(diff_coords)]
    bottom_right = points[np.argmax(sum_coords)]
    bottom_left = points[np.argmin(diff_coords)]
    
    corners = np.array([top_left, top_right, bottom_right, bottom_left])
    
    return corners


def find_paper_boundary(edges, image_shape, verbose=True):
    # Dilate edges to connect nearby segments
    dilated = morphology.binary_dilation(edges > 0, morphology.square(3))
    dilated = morphology.binary_dilation(dilated, morphology.square(3))
    
    # Find contours
    contours = find_contours(dilated)
    
    if len(contours) == 0:
        raise ValueError("No contours found")
    
    # Sort by contour length
    contours = sorted(contours, key=len, reverse=True)
  
    # Try to find a good quadrilateral
    image_area = image_shape[0] * image_shape[1]
    paper_contour = None
    
    for i, contour in enumerate(contours[:5]):
        # Convert from (row, col) to (x, y)
        contour_xy = contour[:, [1, 0]]
        
        # Calculate area
        area = calculate_polygon_area(contour_xy)
        
        # Approximate to polygon
        perimeter = calculate_perimeter(contour_xy)
        tolerance = 0.02 * perimeter
        
        approx = approximate_polygon(contour_xy, tolerance)
        
        if verbose:
            print(f"  Contour {i+1}: {len(contour)} points → {len(approx)} after approximation, area={area:.0f}")
        
        # Look for quadrilateral with significant area
        if len(approx) == 4 and area > image_area * 0.05:
            paper_contour = approx
            if verbose:
                print(f"  ✓ Selected as paper boundary ({area/image_area*100:.1f}% of image)")
            break
    
    if paper_contour is None:
        if verbose:
            print("  Warning: No clear quadrilateral, using extreme points")
        paper_contour = find_extreme_corners(contours[0][:, [1, 0]])
    
    return paper_contour


def order_corners(corners):
    corners = np.array(corners).reshape(4, 2)
    
    sum_coords = corners[:, 0] + corners[:, 1]
    diff_coords = corners[:, 0] - corners[:, 1]
    
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = corners[np.argmin(sum_coords)]
    ordered[1] = corners[np.argmax(diff_coords)]
    ordered[2] = corners[np.argmax(sum_coords)]
    ordered[3] = corners[np.argmin(diff_coords)]
    
    return ordered


def compute_homography(src_points, dst_points):
    assert len(src_points) == 4
    assert len(dst_points) == 4
    
    # Build matrix A for the equation Ah = 0
    # Each point correspondence gives 2 equations
    A = []
    for i in range(4):
        x, y = src_points[i]
        xp, yp = dst_points[i]
        
        # Two equations per correspondence
        A.append([-x, -y, -1, 0, 0, 0, x*xp, y*xp, xp])
        A.append([0, 0, 0, -x, -y, -1, x*yp, y*yp, yp])
    
    A = np.array(A)
    
    # Solve using SVD (Singular Value Decomposition)
    # Solution is the last column of V (smallest singular value)
    U, S, Vt = np.linalg.svd(A)
    h = Vt[-1, :]
    
    # Reshape to 3x3 matrix
    H = h.reshape(3, 3)
    
    # Normalize so that H[2,2] = 1
    H = H / H[2, 2]
    
    return H


def apply_homography(img, H, output_shape):
    h_out, w_out = output_shape
    h_in, w_in = img.shape[:2]
    
    # Compute inverse homography (for inverse mapping)
    H_inv = np.linalg.inv(H)
    
    # Determine if RGB or grayscale
    is_rgb = len(img.shape) == 3
    
    # Create output image
    if is_rgb:
        num_channels = img.shape[2]
        output = np.zeros((h_out, w_out, num_channels), dtype=img.dtype)
    else:
        output = np.zeros((h_out, w_out), dtype=img.dtype)
    
    # Determine white value based on dtype
    is_float = img.dtype in [np.float32, np.float64]
    white_value = 1.0 if is_float else 255
    
    # For each output pixel, find corresponding input pixel
    for i in range(h_out):
        for j in range(w_out):
            # Output pixel in homogeneous coordinates
            p_out = np.array([j, i, 1])
            
            # Map to input coordinates
            p_in = H_inv @ p_out
            x = p_in[0] / p_in[2]
            y = p_in[1] / p_in[2]
            
            # Bilinear interpolation
            if 0 <= x < w_in - 1 and 0 <= y < h_in - 1:
                x0, y0 = int(x), int(y)
                x1, y1 = x0 + 1, y0 + 1
                
                dx = x - x0
                dy = y - y0
                
                if is_rgb:
                    # Interpolate each channel
                    for c in range(num_channels):
                        val = ((1 - dx) * (1 - dy) * img[y0, x0, c] +
                               dx * (1 - dy) * img[y0, x1, c] +
                               (1 - dx) * dy * img[y1, x0, c] +
                               dx * dy * img[y1, x1, c])
                        
                        if is_float:
                            output[i, j, c] = val
                        else:
                            output[i, j, c] = int(val)
                else:
                    # Grayscale
                    val = ((1 - dx) * (1 - dy) * img[y0, x0] +
                           dx * (1 - dy) * img[y0, x1] +
                           (1 - dx) * dy * img[y1, x0] +
                           dx * dy * img[y1, x1])
                    
                    if is_float:
                        output[i, j] = val
                    else:
                        output[i, j] = int(val)
            else:
                # White background for out-of-bounds
                if is_rgb:
                    output[i, j] = [white_value] * num_channels
                else:
                    output[i, j] = white_value
    
    return output


def calculate_output_dimensions(corners):
    top_width = np.linalg.norm(corners[1] - corners[0])
    bottom_width = np.linalg.norm(corners[2] - corners[3])
    left_height = np.linalg.norm(corners[3] - corners[0])
    right_height = np.linalg.norm(corners[2] - corners[1])
    
    width = int(max(top_width, bottom_width))
    height = int(max(left_height, right_height))
    
    return width, height


def correct_perspective(img, output_width=None, output_height=None, 
                       sigma=2.0, verbose=True):
    
    # Check input
    if len(img.shape) == 3:
        image_type = "RGB"
    elif len(img.shape) == 2:
        image_type = "Grayscale"
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")
    
    edges = detect_edges(img, sigma=sigma)
    
    paper_corners = find_paper_boundary(edges, img.shape, verbose=verbose)
    
    corners = order_corners(paper_corners)
    
    if output_width is None or output_height is None:
        output_width, output_height = calculate_output_dimensions(corners)
    
    dst_corners = np.array([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ], dtype=np.float32)
    
    H = compute_homography(corners, dst_corners)
  
    corrected = apply_homography(img, H, (output_height, output_width))
    
    return corrected


def visualize_process(img, edges, corners, corrected):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    cmap = None if len(img.shape) == 3 else 'gray'
    
    # Original
    axes[0, 0].imshow(img, cmap=cmap)
    axes[0, 0].set_title("1. Original Image", fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Edges
    axes[0, 1].imshow(edges, cmap='gray')
    axes[0, 1].set_title("2. Edge Detection\n(skimage Canny)", fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Detected corners
    axes[1, 0].imshow(img, cmap=cmap)
    
    # Draw paper boundary
    corners_closed = np.vstack([corners, corners[0]])
    axes[1, 0].plot(corners_closed[:, 0], corners_closed[:, 1], 
                   'r-', linewidth=3, label='Paper boundary')
    
    # Mark corners
    colors = ['lime', 'cyan', 'yellow', 'magenta']
    labels = ['TL', 'TR', 'BR', 'BL']
    for corner, color, label in zip(corners, colors, labels):
        axes[1, 0].plot(corner[0], corner[1], 'o', color=color, 
                      markersize=15, markeredgecolor='white', markeredgewidth=2)
        axes[1, 0].text(corner[0], corner[1], label,
                      color='black', fontsize=10, fontweight='bold',
                      ha='center', va='center')
    
    axes[1, 0].set_title("3. Detected Corners\n(Douglas-Peucker from scratch)", 
                        fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].axis('off')
    
    # Corrected
    axes[1, 1].imshow(corrected, cmap=cmap)
    axes[1, 1].set_title("4. Corrected Paper\n(Homography from scratch)", 
                        fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()