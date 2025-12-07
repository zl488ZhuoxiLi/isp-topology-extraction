"""
Batch Processing & Comparison Tool
===================================

Process multiple images and compare results side-by-side.
Useful for evaluating model performance on a dataset.
"""

import os
import glob
import numpy as np
import torch
import cv2
import networkx as nx
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from pathlib import Path
from tqdm import tqdm


class BatchProcessor:
    """Process multiple images and generate comparison reports"""
    
    def __init__(self, model_path='best_model.pth'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load model
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=3,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        print(f"✓ Model loaded on {self.device}")
    
    def predict_mask(self, image):
        """Predict segmentation mask"""
        if image.shape[:2] != (512, 512):
            image = cv2.resize(image, (512, 512))
        
        img_tensor = torch.FloatTensor(image.transpose(2, 0, 1) / 255.0)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            mask = output.argmax(dim=1).cpu().numpy()[0]
        
        return mask
    
    def extract_graph_simple(self, mask):
        """Simple graph extraction"""
        from skimage.measure import label, regionprops
        from skimage.morphology import skeletonize
        
        # Extract nodes
        node_mask = (mask == 2).astype(np.uint8)
        labeled = label(node_mask)
        regions = regionprops(labeled)
        nodes = np.array([region.centroid for region in regions])
        
        # Extract edges
        edge_mask = (mask == 1).astype(bool)
        skeleton = skeletonize(edge_mask)
        
        # Build simple graph (connect nearby nodes)
        G = nx.Graph()
        for i, (y, x) in enumerate(nodes):
            G.add_node(i, pos=(x, y))
        
        # Connect nodes that are close
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                dist = np.linalg.norm(nodes[i] - nodes[j])
                if dist < 150:  # threshold
                    G.add_edge(i, j)
        
        return G, nodes
    
    def process_image(self, image_path):
        """Process single image"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Predict
        mask = self.predict_mask(image)
        
        # Extract graph
        try:
            graph, nodes = self.extract_graph_simple(mask)
        except:
            graph = nx.Graph()
            nodes = np.array([])
        
        return {
            'path': image_path,
            'image': cv2.resize(image, (512, 512)),
            'mask': mask,
            'graph': graph,
            'nodes': nodes,
            'num_nodes': len(nodes),
            'num_edges': graph.number_of_edges()
        }
    
    def batch_process(self, input_dir, output_dir='batch_results'):
        """Process all images in a directory"""
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Find all images
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        
        if len(image_paths) == 0:
            print(f"No images found in {input_dir}")
            return []
        
        print(f"Found {len(image_paths)} images")
        
        # Process each image
        results = []
        for img_path in tqdm(image_paths, desc="Processing images"):
            result = self.process_image(img_path)
            if result is not None:
                results.append(result)
                
                # Save individual result
                self.save_result(result, output_dir)
        
        # Create summary report
        self.create_summary_report(results, output_dir)
        
        return results
    
    def save_result(self, result, output_dir):
        """Save individual result"""
        filename = Path(result['path']).stem
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original
        axes[0].imshow(result['image'])
        axes[0].set_title("Input")
        axes[0].axis('off')
        
        # Mask
        axes[1].imshow(result['mask'], cmap='tab10', vmin=0, vmax=2)
        axes[1].set_title("Segmentation")
        axes[1].axis('off')
        
        # Graph
        axes[2].imshow(result['image'])
        if result['graph'].number_of_nodes() > 0:
            pos = nx.get_node_attributes(result['graph'], 'pos')
            nx.draw_networkx(result['graph'], pos, ax=axes[2],
                           node_color='red', node_size=100,
                           with_labels=True, font_size=8)
        axes[2].set_title(f"Graph: {result['num_nodes']} nodes, {result['num_edges']} edges")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{filename}_result.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    def create_summary_report(self, results, output_dir):
        """Create summary report with statistics"""
        if len(results) == 0:
            return
        
        # Calculate statistics
        total_images = len(results)
        total_nodes = sum(r['num_nodes'] for r in results)
        total_edges = sum(r['num_edges'] for r in results)
        avg_nodes = total_nodes / total_images
        avg_edges = total_edges / total_images
        
        # Create visualization grid
        n_samples = min(9, len(results))
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()
        
        for i in range(n_samples):
            result = results[i]
            axes[i].imshow(result['image'])
            
            if result['graph'].number_of_nodes() > 0:
                pos = nx.get_node_attributes(result['graph'], 'pos')
                nx.draw_networkx(result['graph'], pos, ax=axes[i],
                               node_color='red', node_size=50,
                               with_labels=False)
            
            axes[i].set_title(f"{Path(result['path']).name}\n"
                            f"{result['num_nodes']}N, {result['num_edges']}E",
                            fontsize=8)
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(n_samples, 9):
            axes[i].axis('off')
        
        plt.suptitle(f"Batch Processing Results\n"
                    f"Total: {total_images} images | "
                    f"Avg: {avg_nodes:.1f} nodes, {avg_edges:.1f} edges",
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'summary_grid.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Create statistics plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Nodes distribution
        node_counts = [r['num_nodes'] for r in results]
        axes[0].hist(node_counts, bins=20, edgecolor='black', alpha=0.7)
        axes[0].axvline(avg_nodes, color='red', linestyle='--', 
                       label=f'Mean: {avg_nodes:.1f}')
        axes[0].set_xlabel('Number of Nodes')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Node Count Distribution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Edges distribution
        edge_counts = [r['num_edges'] for r in results]
        axes[1].hist(edge_counts, bins=20, edgecolor='black', alpha=0.7)
        axes[1].axvline(avg_edges, color='red', linestyle='--',
                       label=f'Mean: {avg_edges:.1f}')
        axes[1].set_xlabel('Number of Edges')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Edge Count Distribution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'statistics.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save text report
        report_path = os.path.join(output_dir, 'report.txt')
        with open(report_path, 'w') as f:
            f.write("BATCH PROCESSING REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total Images Processed: {total_images}\n")
            f.write(f"Total Nodes Detected: {total_nodes}\n")
            f.write(f"Total Edges Detected: {total_edges}\n")
            f.write(f"Average Nodes per Image: {avg_nodes:.2f}\n")
            f.write(f"Average Edges per Image: {avg_edges:.2f}\n\n")
            f.write("Individual Results:\n")
            f.write("-" * 60 + "\n")
            
            for result in results:
                f.write(f"\n{Path(result['path']).name}\n")
                f.write(f"  Nodes: {result['num_nodes']}\n")
                f.write(f"  Edges: {result['num_edges']}\n")
        
        print(f"\n✓ Summary report saved to '{output_dir}/report.txt'")
        print(f"✓ Statistics plots saved to '{output_dir}/'")


def main():
    """Example usage"""
    print("=" * 70)
    print(" BATCH PROCESSING TOOL")
    print("=" * 70)
    
    print("""
This tool processes multiple images and generates:
  • Individual result visualizations
  • Summary grid showing all results
  • Statistical analysis (histograms)
  • Text report with metrics

Usage:
    processor = BatchProcessor('best_model.pth')
    results = processor.batch_process('input_images/', 'output_results/')

The tool will:
  1. Find all images in input_images/
  2. Process each image (segmentation + graph extraction)
  3. Save individual visualizations
  4. Generate summary reports
    """)
    
    # Example: Generate test images and process them
    print("\nGenerating test images for demonstration...")
    
    from image_to_graph_pipeline import SyntheticGraphGenerator
    
    os.makedirs('test_images', exist_ok=True)
    generator = SyntheticGraphGenerator()
    
    for i in range(5):
        img, _, _, _ = generator.generate_sample()
        cv2.imwrite(f'test_images/graph_{i+1}.png', 
                   cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    print("✓ Created 5 test images in 'test_images/'")
    
    # Process with batch processor (if model exists)
    if os.path.exists('best_model.pth'):
        print("\nProcessing test images...")
        processor = BatchProcessor('best_model.pth')
        results = processor.batch_process('test_images/', 'batch_demo_results')
        print(f"\n✓ Processed {len(results)} images")
        print("✓ Check 'batch_demo_results/' for outputs")
    else:
        print("\n⚠ Model not found. Train a model first:")
        print("  → python image_to_graph_pipeline.py")


if __name__ == "__main__":
    main()
