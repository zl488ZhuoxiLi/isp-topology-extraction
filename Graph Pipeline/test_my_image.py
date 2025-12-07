from inference import GraphSegmentationInference

# Load your trained model
inference = GraphSegmentationInference('best_model.pth')

# Process your image
result = inference.process_image('Azure_global_all.png')

# Print results
print(f"Detected {result['num_nodes']} nodes")
print(f"Detected {result['num_edges']} edges")
print("\nNode coordinates:")
for i, (y, x) in enumerate(result['nodes']):
    print(f"  Node {i}: x={x:.1f}, y={y:.1f}")

print("\nEdge list:")
for (n1, n2) in result['graph'].edges():
    print(f"  Node {n1} -- Node {n2}")

# Save visualization
inference.visualize_result(result, 'my_output.png')
print("\n✓ Visualization saved to 'my_output.png'")

# Export graph in different formats
import networkx as nx

# Convert tuples to strings for GraphML compatibility
graph = result['graph'].copy()
for node in graph.nodes():
    for key, value in graph.nodes[node].items():
        if isinstance(value, tuple):
            graph.nodes[node][key] = str(value)

nx.write_graphml(graph, 'my_graph.graphml')
nx.write_edgelist(result['graph'], 'my_graph.edgelist')
print("✓ Graph exported to .graphml and .edgelist")