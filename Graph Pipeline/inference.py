"""
Inference Script - Use Trained Model on New Images
===================================================

This script loads a trained model and extracts graph structure from new images.
"""

import torch
import numpy as np
import cv2
import networkx as nx
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from image_to_graph_pipeline import GraphExtractor


class GraphSegmentationInference:
    """Run inference on new images"""
    
    def __init__(self, model_path='best_model.pth', device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Load model
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,  # We'll load trained weights
            in_channels=3,
            classes=3,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.extractor = GraphExtractor()
        print(f"✓ Model loaded on {self.device}")
    
    def preprocess_image(self, image_path_or_array):
        """Load and preprocess image"""
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path_or_array
        
        # Resize if needed (model expects 512x512)
        if image.shape[:2] != (512, 512):
            image = cv2.resize(image, (512, 512))
        
        return image
    
    def predict(self, image):
        """Run segmentation prediction"""
        # Normalize and prepare for model
        image_tensor = torch.FloatTensor(image.transpose(2, 0, 1) / 255.0)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(image_tensor)
            mask = output.argmax(dim=1).cpu().numpy()[0]
        
        return mask
    
    def extract_graph_structure(self, mask):
        """Extract graph from segmentation mask"""
        graph, nodes, skeleton = self.extractor.extract_graph(mask)
        return graph, nodes, skeleton
    
    def process_image(self, image_path_or_array):
        """Complete pipeline: image -> graph"""
        # Load image
        image = self.preprocess_image(image_path_or_array)
        
        # Predict mask
        mask = self.predict(image)
        
        # Extract graph
        graph, nodes, skeleton = self.extract_graph_structure(mask)
        
        return {
            'image': image,
            'mask': mask,
            'graph': graph,
            'nodes': nodes,
            'skeleton': skeleton,
            'num_nodes': graph.number_of_nodes(),
            'num_edges': graph.number_of_edges(),
            'adjacency_matrix': nx.adjacency_matrix(graph).todense()
        }
    
    def visualize_result(self, result, save_path=None):
        """Visualize the extracted graph"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(result['image'])
        axes[0].set_title("Input Image")
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(result['mask'], cmap='tab10', vmin=0, vmax=2)
        axes[1].set_title("Segmentation\n0=BG, 1=Edge, 2=Node")
        axes[1].axis('off')
        
        # Extracted graph
        axes[2].imshow(result['image'])
        pos = nx.get_node_attributes(result['graph'], 'pos')
        if pos:
            nx.draw_networkx(result['graph'], pos, ax=axes[2], 
                           node_color='red', node_size=200, 
                           with_labels=True, font_color='white',
                           edge_color='blue', width=2)
        axes[2].set_title(f"Extracted Graph\nNodes: {result['num_nodes']}, Edges: {result['num_edges']}")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        return fig


def main():
    """Example usage"""
    print("=" * 60)
    print("GRAPH EXTRACTION - INFERENCE")
    print("=" * 60)
    
    # Initialize inference engine
    inference = GraphSegmentationInference(model_path='best_model.pth')
    
    # Example 1: Generate a test image
    print("\nGenerating test image...")
    from image_to_graph_pipeline import SyntheticGraphGenerator
    
    generator = SyntheticGraphGenerator()
    test_image, _, _, _ = generator.generate_sample()
    
    # Process the image
    print("Running inference...")
    result = inference.process_image(test_image)
    
    # Print results
    print("\n" + "=" * 60)
    print("EXTRACTION RESULTS")
    print("=" * 60)
    print(f"Detected Nodes: {result['num_nodes']}")
    print(f"Detected Edges: {result['num_edges']}")
    print(f"\nNode Coordinates:")
    for i, (y, x) in enumerate(result['nodes']):
        print(f"  Node {i}: ({x:.1f}, {y:.1f})")
    
    print(f"\nEdge List:")
    for (n1, n2) in result['graph'].edges():
        print(f"  {n1} -- {n2}")
    
    print(f"\nAdjacency Matrix:")
    print(result['adjacency_matrix'])
    
    # Visualize
    inference.visualize_result(result, save_path='inference_result.png')
    
    print("\n✓ Complete! Check 'inference_result.png'")
    
    # Example 2: Process your own image
    print("\n" + "=" * 60)
    print("TO USE ON YOUR OWN IMAGE:")
    print("=" * 60)
    print("""
    from inference import GraphSegmentationInference
    
    # Initialize
    inference = GraphSegmentationInference('best_model.pth')
    
    # Process image
    result = inference.process_image('your_image.jpg')
    
    # Get graph
    graph = result['graph']
    nodes = result['nodes']
    edges = list(graph.edges())
    adjacency = result['adjacency_matrix']
    
    # Visualize
    inference.visualize_result(result, 'output.png')
    """)


if __name__ == "__main__":
    main()
