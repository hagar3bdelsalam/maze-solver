import numpy as np
from .morphology import morphological_dilate


# -------------------------------------------------------------------
# Node class
# -------------------------------------------------------------------
class Node:
    def __init__(self, name, x, y):
        self.name = name
        self.position = (x, y)
        self.neighbors = []

    def add_neighbor(self, node, distance=1):
        self.neighbors.append((node, distance))

    def get_neighbors(self):
        return self.neighbors


# -------------------------------------------------------------------
# Endpoint detection
# -------------------------------------------------------------------
def detect_endpoints(wall_skeleton, bounds, dilation_iter=5, window=5):
    """
    Detect maze start and end points and return them as Node objects
    """

    def median_point(points):
        pts = np.array(points)
        return tuple(np.median(pts, axis=0).astype(int))

    # Dilate skeleton to close small gaps
    wall_skeleton = morphological_dilate(wall_skeleton, dilation_iter)

    top, bottom, left, right = bounds
    rows, cols = wall_skeleton.shape

    endpoints = []

    # ---------------- LEFT border ----------------
    left_candidates = []
    for r in range(top + window, bottom - window + 1):
        c = left
        span = wall_skeleton[
            r, max(0, c - window) : min(cols, c + window + 1)
        ]
        if np.sum(span) == 0:
            left_candidates.append((r, c))

    if left_candidates:
        endpoints.append(median_point(left_candidates))

    # ---------------- RIGHT border ----------------
    right_candidates = []
    for r in range(top + window, bottom - window + 1):
        c = right
        span = wall_skeleton[
            r, max(0, c - window) : min(cols, c + window + 1)
        ]
        if np.sum(span) == 0:
            right_candidates.append((r, c))

    if right_candidates:
        endpoints.append(median_point(right_candidates))

    # ---------------- TOP border ----------------
    top_candidates = []
    for c in range(left + window, right - window + 1):
        r = top
        span = wall_skeleton[
            max(0, r - window) : min(rows, r + window + 1), c
        ]
        if np.sum(span) == 0:
            top_candidates.append((r, c))

    if top_candidates:
        endpoints.append(median_point(top_candidates))

    # ---------------- BOTTOM border ----------------
    bottom_candidates = []
    for c in range(left + window, right - window + 1):
        r = bottom
        span = wall_skeleton[
            max(0, r - window) : min(rows, r + window + 1), c
        ]
        if np.sum(span) == 0:
            bottom_candidates.append((r, c))

    if bottom_candidates:
        endpoints.append(median_point(bottom_candidates))

    # ---------------- Select best two ----------------
    if len(endpoints) > 2:
        max_dist = 0
        best_pair = None
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                d = np.linalg.norm(
                    np.array(endpoints[i]) - np.array(endpoints[j])
                )
                if d > max_dist:
                    max_dist = d
                    best_pair = (endpoints[i], endpoints[j])
        endpoints = list(best_pair)

    if len(endpoints) != 2:
        raise ValueError(f"Expected 2 maze endpoints, found {len(endpoints)}")

    # ---------------- Convert to Node objects ----------------
    (r1, c1), (r2, c2) = endpoints

    start_node = Node("start", x=c1, y=r1)
    end_node   = Node("end",   x=c2, y=r2)

    return start_node, end_node
