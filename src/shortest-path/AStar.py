import heapq

class Node:
    def __init__(self, name, x, y):
        self.name = name           
        self.position = (x, y)      
        self.neighbors = []       

def heuristic(current_node, goal_node):
    """
    Calculates Manhattan distance between two Node objects.
    h(n) = |x1 - x2| + |y1 - y2| 
    """
    x1, y1 = current_node.position
    x2, y2 = goal_node.position
    return abs(x1 - x2) + abs(y1 - y2)

def find_optimal_path(start, end):
    # open_list stores: (f_score, tie_breaker, node_object)
    open_list = [(0, id(start), start)]
    
    # g_score: Actual distance from start to node
    g_score = {start.name: 0}
    parent = {}
    closed_set = set() 

    while open_list:
        _, _, current = heapq.heappop(open_list)

        if current.name in closed_set:
            continue
        
        if current == end:
            return reconstruct_path(parent, end)

        closed_set.add(current.name)

        for neighbor_info in current.neighbors:
            if isinstance(neighbor_info, tuple):
                neighbor, cost_to_neighbor = neighbor_info
            else:
                neighbor = neighbor_info
                cost_to_neighbor = 1
            
            tentative_g = g_score[current.name] + cost_to_neighbor
            
            if tentative_g < g_score.get(neighbor.name, float('inf')):
                parent[neighbor] = current
                g_score[neighbor.name] = tentative_g
                
                f_score = tentative_g + heuristic(neighbor, end) 
                heapq.heappush(open_list, (f_score, id(neighbor), neighbor))
    return None

def reconstruct_path(parent, current):
    """Trace back from goal to start [cite: 45]"""
    path = []
    while current in parent:
        path.append(current)
        current = parent[current]
    path.append(current) # Add start node
    return path[::-1] # Start to End