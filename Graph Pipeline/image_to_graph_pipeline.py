"""
Complete Image-to-Graph Segmentation Pipeline
==============================================

This pipeline converts cable network/graph images into structured graphs with:
- Node detection and localization
- Edge detection and connectivity
- Graph adjacency matrix extraction

Pipeline stages:
1. Generate synthetic training data
2. Train U-Net segmentation model
3. Extract graph structure from segmentation masks
4. Visualize results
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import networkx as nx
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize, dilation, disk
from skimage.measure import label, regionprops
from scipy.spatial.distance import cdist
import segmentation_models_pytorch as smp
from tqdm import tqdm
import random
from pathlib import Path


# ==========================================
# 1. SYNTHETIC DATA GENERATION
# ==========================================

class SyntheticGraphGenerator:
    """Generate synthetic graph images with ground truth masks"""
    
    def __init__(self, img_size=512, node_radius=8, edge_width=4):
        self.img_size = img_size
        self.node_radius = node_radius
        self.edge_width = edge_width
    
    def generate_sample(self):
        """Generate one synthetic graph image + masks"""
        # Create blank canvases
        image = np.ones((self.img_size, self.img_size, 3), dtype=np.uint8) * 255
        node_mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        edge_mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        
        # Generate random graph
        num_nodes = random.randint(5, 20)
        G = nx.random_geometric_graph(num_nodes, 0.3, seed=random.randint(0, 10000))
        
        # Scale positions to image size
        pos = nx.get_node_attributes(G, 'pos')
        scaled_pos = {}
        for node, (x, y) in pos.items():
            margin = 50
            sx = int(x * (self.img_size - 2*margin) + margin)
            sy = int(y * (self.img_size - 2*margin) + margin)
            scaled_pos[node] = (sx, sy)
        
        # Draw edges first (so nodes appear on top)
        for (n1, n2) in G.edges():
            pt1 = scaled_pos[n1]
            pt2 = scaled_pos[n2]
            
            # Draw on image (black line)
            cv2.line(image, pt1, pt2, (0, 0, 0), self.edge_width)
            # Draw on edge mask
            cv2.line(edge_mask, pt1, pt2, 1, self.edge_width)
        
        # Draw nodes
        for node, (x, y) in scaled_pos.items():
            # Draw on image (blue circle)
            cv2.circle(image, (x, y), self.node_radius, (255, 0, 0), -1)
            cv2.circle(image, (x, y), self.node_radius, (0, 0, 0), 2)  # border
            # Draw on node mask
            cv2.circle(node_mask, (x, y), self.node_radius, 2, -1)
        
        # Create combined mask: 0=background, 1=edge, 2=node
        mask = edge_mask.copy()
        mask[node_mask == 2] = 2
        
        return image, mask, G, scaled_pos
    
    def generate_dataset(self, num_samples=100):
        """Generate multiple samples"""
        images, masks, graphs, positions = [], [], [], []
        
        for _ in tqdm(range(num_samples), desc="Generating synthetic data"):
            img, msk, graph, pos = self.generate_sample()
            images.append(img)
            masks.append(msk)
            graphs.append(graph)
            positions.append(pos)
        
        return images, masks, graphs, positions


# ==========================================
# 2. DATASET CLASS
# ==========================================

class GraphSegmentationDataset(Dataset):
    """PyTorch dataset for graph segmentation"""
    
    def __init__(self, images, masks, augment=False):
        self.images = images
        self.masks = masks
        self.augment = augment
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx].copy()
        mask = self.masks[idx].copy()
        
        # Simple augmentation
        if self.augment and random.random() > 0.5:
            # Random flip
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)
            # Random rotation
            if random.random() > 0.5:
                angle = random.randint(-30, 30)
                M = cv2.getRotationMatrix2D((image.shape[1]//2, image.shape[0]//2), angle, 1)
                image = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
                mask = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]))
        
        # Normalize image
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
        
        return torch.FloatTensor(image), torch.LongTensor(mask)


# ==========================================
# 3. TRAINING PIPELINE
# ==========================================

class GraphSegmentationTrainer:
    """Train U-Net for graph segmentation"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.best_loss = float('inf')
    
    def train_epoch(self, dataloader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        
        for images, masks in tqdm(dataloader, desc="Training"):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def validate(self, dataloader, criterion):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for images, masks in dataloader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, masks)
                total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def train(self, train_loader, val_loader, epochs=50, lr=1e-4):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            val_loss = self.validate(val_loader, criterion)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            scheduler.step(val_loss)
            
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                torch.save(self.model.state_dict(), 'best_model.pth')
                print("✓ Model saved!")
        
        return history


# ==========================================
# 4. GRAPH EXTRACTION FROM MASK
# ==========================================

class GraphExtractor:
    """Extract graph structure from segmentation mask"""
    
    def __init__(self, node_class=2, edge_class=1):
        self.node_class = node_class
        self.edge_class = edge_class
    
    def extract_nodes(self, mask):
        """Extract node centers from mask"""
        node_mask = (mask == self.node_class).astype(np.uint8)
        
        # Find connected components
        labeled = label(node_mask)
        regions = regionprops(labeled)
        
        # Get centroids
        node_centers = np.array([region.centroid for region in regions])
        
        return node_centers
    
    def extract_edges_skeleton(self, mask):
        """Extract edge skeleton"""
        edge_mask = (mask == self.edge_class).astype(bool)
        
        # Skeletonize to get single-pixel edges
        skeleton = skeletonize(edge_mask)
        
        return skeleton.astype(np.uint8)
    
    def build_graph(self, node_centers, skeleton, max_distance=50):
        """Build NetworkX graph from nodes and skeleton"""
        G = nx.Graph()
        
        # Add nodes
        for i, (y, x) in enumerate(node_centers):
            G.add_node(i, pos=(x, y))
        
        # For each pair of nodes, check if connected via skeleton
        skeleton_points = np.argwhere(skeleton > 0)
        
        if len(skeleton_points) == 0:
            return G
        
        for i, center1 in enumerate(node_centers):
            for j, center2 in enumerate(node_centers):
                if i >= j:
                    continue
                
                # Check if there's a skeleton path between these nodes
                # Simple heuristic: if both nodes are close to skeleton points
                dist1 = np.min(cdist([center1], skeleton_points))
                dist2 = np.min(cdist([center2], skeleton_points))
                
                # If both nodes are near skeleton and close to each other
                node_dist = np.linalg.norm(center1 - center2)
                
                if dist1 < max_distance and dist2 < max_distance and node_dist < 200:
                    # More sophisticated: check if skeleton connects them
                    # For simplicity, we assume they're connected
                    G.add_edge(i, j)
        
        return G
    
    def extract_graph(self, mask):
        """Complete extraction pipeline"""
        node_centers = self.extract_nodes(mask)
        skeleton = self.extract_edges_skeleton(mask)
        graph = self.build_graph(node_centers, skeleton)
        
        return graph, node_centers, skeleton


# ==========================================
# 5. VISUALIZATION UTILITIES
# ==========================================

def visualize_results(image, mask_gt, mask_pred, graph_gt, graph_pred):
    """Visualize all pipeline stages"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    # Ground truth mask
    axes[0, 1].imshow(mask_gt, cmap='tab10', vmin=0, vmax=2)
    axes[0, 1].set_title("Ground Truth Mask")
    axes[0, 1].axis('off')
    
    # Predicted mask
    axes[0, 2].imshow(mask_pred, cmap='tab10', vmin=0, vmax=2)
    axes[0, 2].set_title("Predicted Mask")
    axes[0, 2].axis('off')
    
    # Ground truth graph
    axes[1, 0].imshow(image)
    pos_gt = nx.get_node_attributes(graph_gt, 'pos')
    if pos_gt:
        nx.draw_networkx(graph_gt, pos_gt, ax=axes[1, 0], node_color='red', 
                        node_size=100, with_labels=False)
    axes[1, 0].set_title("Ground Truth Graph")
    axes[1, 0].axis('off')
    
    # Predicted graph
    axes[1, 1].imshow(image)
    pos_pred = nx.get_node_attributes(graph_pred, 'pos')
    if pos_pred:
        nx.draw_networkx(graph_pred, pos_pred, ax=axes[1, 1], node_color='blue',
                        node_size=100, with_labels=False)
    axes[1, 1].set_title("Predicted Graph")
    axes[1, 1].axis('off')
    
    # Comparison
    axes[1, 2].text(0.5, 0.7, f"GT Nodes: {graph_gt.number_of_nodes()}", 
                    ha='center', fontsize=12)
    axes[1, 2].text(0.5, 0.6, f"GT Edges: {graph_gt.number_of_edges()}", 
                    ha='center', fontsize=12)
    axes[1, 2].text(0.5, 0.4, f"Pred Nodes: {graph_pred.number_of_nodes()}", 
                    ha='center', fontsize=12)
    axes[1, 2].text(0.5, 0.3, f"Pred Edges: {graph_pred.number_of_edges()}", 
                    ha='center', fontsize=12)
    axes[1, 2].set_title("Statistics")
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    return fig


# ==========================================
# 6. MAIN PIPELINE
# ==========================================

def main():
    """Run complete pipeline"""
    print("=" * 60)
    print("IMAGE-TO-GRAPH SEGMENTATION PIPELINE")
    print("=" * 60)
    
    # Configuration
    IMG_SIZE = 512
    BATCH_SIZE = 8
    EPOCHS = 30
    NUM_TRAIN = 200
    NUM_VAL = 50
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    # Step 1: Generate synthetic data
    print("\n[1/5] Generating synthetic training data...")
    generator = SyntheticGraphGenerator(img_size=IMG_SIZE)
    
    train_images, train_masks, train_graphs, train_pos = generator.generate_dataset(NUM_TRAIN)
    val_images, val_masks, val_graphs, val_pos = generator.generate_dataset(NUM_VAL)
    
    print(f"✓ Generated {NUM_TRAIN} training samples")
    print(f"✓ Generated {NUM_VAL} validation samples")
    
    # Step 2: Create datasets
    print("\n[2/5] Creating datasets...")
    train_dataset = GraphSegmentationDataset(train_images, train_masks, augment=True)
    val_dataset = GraphSegmentationDataset(val_images, val_masks, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Step 3: Create model
    print("\n[3/5] Creating U-Net model...")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=3,  # background, edge, node
    )
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Step 4: Train model
    print("\n[4/5] Training model...")
    trainer = GraphSegmentationTrainer(model, device=device)
    history = trainer.train(train_loader, val_loader, epochs=EPOCHS)
    
    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History')
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("✓ Training history saved to 'training_history.png'")
    
    # Step 5: Test on validation sample
    print("\n[5/5] Testing on sample...")
    model.eval()
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pth'))
    
    # Get a test sample
    test_idx = 0
    test_image = val_images[test_idx]
    test_mask_gt = val_masks[test_idx]
    test_graph_gt = val_graphs[test_idx]
    
    # Predict
    with torch.no_grad():
        image_tensor = torch.FloatTensor(test_image.transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)
        output = model(image_tensor)
        pred_mask = output.argmax(dim=1).cpu().numpy()[0]
    
    # Extract graph from prediction
    extractor = GraphExtractor()
    graph_pred, nodes_pred, skeleton_pred = extractor.extract_graph(pred_mask)
    
    # Visualize
    fig = visualize_results(test_image, test_mask_gt, pred_mask, 
                           test_graph_gt, graph_pred)
    plt.savefig('pipeline_results.png', dpi=150, bbox_inches='tight')
    print("✓ Results saved to 'pipeline_results.png'")
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nFiles created:")
    print("  - best_model.pth (trained model)")
    print("  - training_history.png (loss curves)")
    print("  - pipeline_results.png (example results)")
    print("\nYou can now use this model to segment new graph images!")


if __name__ == "__main__":
    main()
