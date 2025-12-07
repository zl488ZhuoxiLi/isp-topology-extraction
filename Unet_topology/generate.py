"""
Synthetic Topology Graph Generator
Generates: images, masks, ground truth JSON
"""

import os
import cv2
import numpy as np
import random
import json
from tqdm import tqdm
import glob
import math

# ---------------------------------------------------------------
# Configuration Parameters
# ---------------------------------------------------------------
OUTPUT_ROOT = "Synthetic_Test"
MAP_DIR = "assets"
IMG_SIZE = (512, 512)

# Node and edge visualization
NODE_RADIUS = 6
EDGE_THICKNESS = 4

# Node placement region (relative to image size)
MAP_REGION = {
    "xmin": 0.30, "xmax": 0.80,
    "ymin": 0.20, "ymax": 0.80
}

# Graph structure constraints
MAX_EDGES_PER_NODE = 3

# New: Enhanced sampling parameters
NODES_MIN = 5
NODES_MAX = 20
RADIUS_MIN = 0.25  # Min connection radius (relative to diagonal)
RADIUS_MAX = 0.40  # Max connection radius (relative to diagonal)
EXTRA_EDGE_PROB = 0.3

# Graph generation methods
GRAPH_TYPES = ['geometric', 'erdos_renyi', 'barabasi_albert']

# ---------------------------------------------------------------
# Background Image Loading
# ---------------------------------------------------------------
def load_background_images():
    """Load all available background images from MAP_DIR"""
    map_images = []
    for ext in ["png", "jpg", "jpeg"]:
        map_images.extend(glob.glob(os.path.join(MAP_DIR, f"*.{ext}")))
    return map_images

def get_random_background(W, H):
    """Get random background image or create gray background"""
    map_images = load_background_images()
    
    if len(map_images) == 0:
        bg = np.full((H, W, 3), (240, 240, 240), np.uint8)
    else:
        bg_path = random.choice(map_images)
        bg = cv2.imread(bg_path)
        if bg is None:
            bg = np.full((H, W, 3), (240, 240, 240), np.uint8)
        else:
            bg = cv2.resize(bg, (W, H))
    return bg

# ---------------------------------------------------------------
# Parameter Sampling
# ---------------------------------------------------------------
def sample_graph_parameters():
    """
    Sample graph generation parameters
    Returns: (n_nodes, connection_radius_px, graph_type)
    """
    # Sample number of nodes: uniform discrete distribution
    n_nodes = random.randint(NODES_MIN, NODES_MAX)
    
    # Sample connection radius: uniform continuous distribution
    W, H = IMG_SIZE
    diagonal = math.sqrt(W**2 + H**2)
    radius_ratio = random.uniform(RADIUS_MIN, RADIUS_MAX)
    connection_radius = int(diagonal * radius_ratio)
    
    # Randomly select graph type
    graph_type = random.choice(GRAPH_TYPES)
    
    return n_nodes, connection_radius, graph_type

# ---------------------------------------------------------------
# Node Generation
# ---------------------------------------------------------------
def random_node_positions(n_nodes, W, H, region=MAP_REGION, min_dist=30):
    """
    Generate random node positions with minimum distance constraint
    """
    xmin, xmax = int(W * region["xmin"]), int(W * region["xmax"])
    ymin, ymax = int(H * region["ymin"]), int(H * region["ymax"])
    
    positions = []
    max_attempts = n_nodes * 100
    
    for _ in range(max_attempts):
        if len(positions) >= n_nodes:
            break
            
        x = random.randint(xmin, xmax)
        y = random.randint(ymin, ymax)
        
        # Check minimum distance constraint
        too_close = False
        for (px, py) in positions:
            if math.sqrt((x-px)**2 + (y-py)**2) < min_dist:
                too_close = True
                break
        
        if not too_close:
            positions.append((x, y))
    
    return positions

# ---------------------------------------------------------------
# Edge Generation - Graph Type Specific
# ---------------------------------------------------------------
def generate_geometric_edges(positions, connection_radius):
    """Generate edges for geometric random graph"""
    if len(positions) < 2:
        return []
    
    edges = []
    n = len(positions)
    
    # Minimum spanning tree for connectivity
    mst_edges = []
    connected = {0}
    unconnected = set(range(1, n))
    
    while unconnected:
        min_dist = float('inf')
        best_edge = None
        
        for i in connected:
            for j in unconnected:
                d = math.dist(positions[i], positions[j])
                if d < min_dist:
                    min_dist = d
                    best_edge = (i, j)
        
        if best_edge:
            i, j = best_edge
            mst_edges.append((positions[i], positions[j]))
            connected.add(j)
            unconnected.remove(j)
    
    edges.extend(mst_edges)
    
    # Additional edges within connection radius
    edge_count = {}
    for p1, p2 in edges:
        edge_count[p1] = edge_count.get(p1, 0) + 1
        edge_count[p2] = edge_count.get(p2, 0) + 1
    
    for i in range(n):
        if edge_count.get(positions[i], 0) >= MAX_EDGES_PER_NODE:
            continue
            
        for j in range(i + 1, n):
            if edge_count.get(positions[j], 0) >= MAX_EDGES_PER_NODE:
                continue
            
            if (positions[i], positions[j]) in edges or (positions[j], positions[i]) in edges:
                continue
            
            d = math.dist(positions[i], positions[j])
            if d < connection_radius and random.random() < EXTRA_EDGE_PROB:
                edges.append((positions[i], positions[j]))
                edge_count[positions[i]] = edge_count.get(positions[i], 0) + 1
                edge_count[positions[j]] = edge_count.get(positions[j], 0) + 1
    
    return edges

def generate_erdos_renyi_edges(positions, connection_radius):
    """Generate edges for Erdős-Rényi random graph"""
    if len(positions) < 2:
        return []
    
    edges = []
    n = len(positions)
    
    # Probability based on connection radius and node density
    region_area = (MAP_REGION["xmax"] - MAP_REGION["xmin"]) * IMG_SIZE[0] * \
                  (MAP_REGION["ymax"] - MAP_REGION["ymin"]) * IMG_SIZE[1]
    density = n / region_area
    p = min(0.5, density * math.pi * (connection_radius ** 2))
    
    # Ensure connectivity with MST first
    mst_edges = []
    connected = {0}
    unconnected = set(range(1, n))
    
    while unconnected:
        min_dist = float('inf')
        best_edge = None
        
        for i in connected:
            for j in unconnected:
                d = math.dist(positions[i], positions[j])
                if d < min_dist:
                    min_dist = d
                    best_edge = (i, j)
        
        if best_edge:
            i, j = best_edge
            mst_edges.append((positions[i], positions[j]))
            connected.add(j)
            unconnected.remove(j)
    
    edges.extend(mst_edges)
    
    # Random edges based on Erdős-Rényi model
    for i in range(n):
        for j in range(i + 1, n):
            if (positions[i], positions[j]) in edges or (positions[j], positions[i]) in edges:
                continue
            
            d = math.dist(positions[i], positions[j])
            if d < connection_radius and random.random() < p:
                edges.append((positions[i], positions[j]))
    
    return edges

def generate_barabasi_albert_edges(positions, connection_radius):
    """Generate edges for Barabási-Albert preferential attachment graph"""
    if len(positions) < 2:
        return []
    
    edges = []
    n = len(positions)
    
    # Start with 2 connected nodes
    if n >= 2:
        edges.append((positions[0], positions[1]))
    
    # Preferential attachment growth
    for new_node_idx in range(2, n):
        degrees = [0] * new_node_idx
        
        # Calculate degrees of existing nodes
        for p1, p2 in edges:
            for idx, pos in enumerate(positions[:new_node_idx]):
                if pos == p1 or pos == p2:
                    degrees[idx] += 1
        
        total_degree = sum(degrees)
        
        # Connect to m existing nodes (m <= MAX_EDGES_PER_NODE/2)
        m = min(2, MAX_EDGES_PER_NODE // 2)
        connections_made = 0
        
        for attempt in range(new_node_idx * 2):
            if connections_made >= m:
                break
                
            # Preferential attachment probability
            for existing_idx in range(new_node_idx):
                if connections_made >= m:
                    break
                    
                if (positions[existing_idx], positions[new_node_idx]) in edges or \
                   (positions[new_node_idx], positions[existing_idx]) in edges:
                    continue
                
                d = math.dist(positions[existing_idx], positions[new_node_idx])
                if d > connection_radius:
                    continue
                
                # Probability proportional to degree
                if total_degree > 0:
                    prob = degrees[existing_idx] / total_degree
                else:
                    prob = 1.0 / new_node_idx
                
                if random.random() < prob * 0.5:
                    edges.append((positions[existing_idx], positions[new_node_idx]))
                    connections_made += 1
                    degrees[existing_idx] += 1
                    total_degree += 1
    
    return edges

def generate_edges(positions, connection_radius, graph_type):
    """Generate edges based on specified graph type"""
    if graph_type == 'geometric':
        return generate_geometric_edges(positions, connection_radius)
    elif graph_type == 'erdos_renyi':
        return generate_erdos_renyi_edges(positions, connection_radius)
    elif graph_type == 'barabasi_albert':
        return generate_barabasi_albert_edges(positions, connection_radius)
    else:
        return generate_geometric_edges(positions, connection_radius)  # default

# ---------------------------------------------------------------
# Topology Generation with Ground Truth
# ---------------------------------------------------------------
def draw_topology_with_gt(n_nodes, connection_radius, graph_type, W, H):
    """
    Generate topology graph with ground truth coordinates
    Returns: image, edge_mask, node_mask, ground_truth
    """
    # Create canvas
    img = get_random_background(W, H)
    edge_mask = np.zeros((H, W), dtype=np.uint8)
    node_mask = np.zeros((H, W), dtype=np.uint8)
    
    # Generate nodes and edges
    positions = random_node_positions(n_nodes, W, H)
    edges = generate_edges(positions, connection_radius, graph_type)
    
    # Draw edges
    for p1, p2 in edges:
        cv2.line(img, p1, p2, (0, 0, 0), EDGE_THICKNESS)
        cv2.line(edge_mask, p1, p2, 255, EDGE_THICKNESS)
    
    # Draw nodes
    for p in positions:
        cv2.circle(img, p, NODE_RADIUS, (255, 0, 10), -1)
        cv2.circle(node_mask, p, NODE_RADIUS, 255, -1)
    
    # Build ground truth data
    ground_truth = {
        'graph_type': graph_type,
        'connection_radius_px': connection_radius,
        'connection_radius_ratio': connection_radius / math.sqrt(W**2 + H**2),
        'nodes': [
            {
                'id': i,
                'x': int(x),
                'y': int(y),
                'degree': 0  # Will be calculated below
            } 
            for i, (x, y) in enumerate(positions)
        ],
        'edges': [],
        'num_nodes': len(positions),
        'num_edges': len(edges),
        'image_size': {'width': W, 'height': H}
    }
    
    # Add edges and calculate node degrees
    for i, (p1, p2) in enumerate(edges):
        # Find node indices
        node1_idx = positions.index(p1)
        node2_idx = positions.index(p2)
        
        ground_truth['edges'].append({
            'id': i,
            'start_node_id': node1_idx,
            'end_node_id': node2_idx,
            'length_px': int(math.dist(p1, p2))
        })
        
        # Update degrees
        ground_truth['nodes'][node1_idx]['degree'] += 1
        ground_truth['nodes'][node2_idx]['degree'] += 1
    
    return img, edge_mask, node_mask, ground_truth

# ---------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------
def main():
    """Generate synthetic test dataset"""
    print("Generating synthetic test data with ground truth...")
    print(f"Output directory: {OUTPUT_ROOT}")
    
    # Create directory structure
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    img_dir = os.path.join(OUTPUT_ROOT, "images")
    edge_mask_dir = os.path.join(OUTPUT_ROOT, "masks", "edge")
    node_mask_dir = os.path.join(OUTPUT_ROOT, "masks", "node")
    multi_mask_dir = os.path.join(OUTPUT_ROOT, "multi_mask")
    gt_dir = os.path.join(OUTPUT_ROOT, "ground_truth")
    
    for dir_path in [img_dir, edge_mask_dir, node_mask_dir, multi_mask_dir, gt_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Generate test images
    num_test_images = 20
    print(f"\nGenerating {num_test_images} test images...")
    
    for i in tqdm(range(num_test_images)):
        H, W = IMG_SIZE
        
        # Sample parameters
        n_nodes, connection_radius, graph_type = sample_graph_parameters()
        
        # Generate data
        img, edge_mask, node_mask, ground_truth = draw_topology_with_gt(
            n_nodes, connection_radius, graph_type, W, H
        )
        
        # Create multi-class mask
        multi_mask = np.zeros((H, W), dtype=np.uint8)
        multi_mask[edge_mask > 0] = 100  # Edge class
        multi_mask[node_mask > 0] = 200  # Node class
        
        # Save files
        name = f"test_{i:03d}.png"
        
        cv2.imwrite(os.path.join(img_dir, name), img)
        cv2.imwrite(os.path.join(edge_mask_dir, name), edge_mask)
        cv2.imwrite(os.path.join(node_mask_dir, name), node_mask)
        cv2.imwrite(os.path.join(multi_mask_dir, name), multi_mask)
        
        # Save ground truth JSON
        json_name = f"test_{i:03d}_gt.json"
        with open(os.path.join(gt_dir, json_name), 'w') as f:
            json.dump(ground_truth, f, indent=2)
    
    print(f"\n✅ Dataset generation complete!")
    print(f"\n📁 Directory structure:")
    print(f"  {OUTPUT_ROOT}/")
    print(f"  ├── images/")
    print(f"  ├── masks/")
    print(f"  │   ├── edge/")
    print(f"  │   └── node/")
    print(f"  ├── multi_mask/")
    print(f"  └── ground_truth/")
    
    # Display parameter distribution
    print(f"\n📊 Parameter distributions:")
    print(f"  • Number of nodes: Uniform({NODES_MIN}, {NODES_MAX})")
    print(f"  • Connection radius: Uniform({RADIUS_MIN:.2f}, {RADIUS_MAX:.2f}) * diagonal")
    print(f"  • Graph types: {GRAPH_TYPES}")
    
    # Show first example
    print(f"\n📄 Example ground truth (test_000_gt.json):")
    example_file = os.path.join(gt_dir, "test_000_gt.json")
    if os.path.exists(example_file):
        with open(example_file, 'r') as f:
            example_gt = json.load(f)
            summary = {
                'graph_type': example_gt['graph_type'],
                'num_nodes': example_gt['num_nodes'],
                'num_edges': example_gt['num_edges'],
                'connection_radius_px': example_gt['connection_radius_px']
            }
            print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()