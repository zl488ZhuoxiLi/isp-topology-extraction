import os
import pandas as pd
import folium
from coordinate_converter import pixel_to_latlon, batch_pixel_to_latlon
from collections import defaultdict

def main():
    print("=" * 70)
    print("Network Topology to Geographic Coordinate Mapping")
    print("=" * 70)

    # 1. Load node data
    nodes_file = 'data/nodes.csv'
    edges_file = 'data/edges.csv'

    if not os.path.exists(nodes_file):
        print(f"\nError: Cannot find {nodes_file}")
        print("Please ensure data/nodes.csv exists")
        print("\nFile format should be:")
        print("node_id,x,y")
        print("1,256,150")
        print("2,200,250")
        return

    print(f"\nReading node data: {nodes_file}")
    df_nodes = pd.read_csv(nodes_file)
    print(f"   Total {len(df_nodes)} nodes")

    # Load edge data
    df_edges = None
    if os.path.exists(edges_file):
        print(f"Reading edge data: {edges_file}")
        df_edges = pd.read_csv(edges_file)
        print(f"   Total {len(df_edges)} edges")

    # 2. Convert coordinates
    print("\nConverting pixel coordinates to latitude/longitude...")

    pixels = list(zip(df_nodes['x'], df_nodes['y']))
    coords = batch_pixel_to_latlon(pixels)

    # Add latitude/longitude columns
    df_nodes['latitude'] = [lat for lat, lon in coords]
    df_nodes['longitude'] = [lon for lat, lon in coords]

    # Add location labels (infer state based on lat/lon)
    def get_location_name(lat, lon):
        """Simple state inference based on lat/lon ranges"""
        # Infer state based on lat/lon
        if lat > 46 and lon < -120:
            return "Washington"
        elif lat > 45 and lon > -95:
            return "Wisconsin"
        elif lat > 41 and lon > -100 and lon < -90:
            return "Iowa"
        elif lat > 41 and lon < -87:
            return "Illinois"
        elif lat > 41 and lon < -100:
            return "Wyoming"
        elif lat > 39 and lat < 41 and lon < -102:
            return "Colorado"
        elif lat > 38 and lat < 40 and lon > -106:
            return "Missouri"
        elif lat > 35 and lat < 37 and lon > -100 and lon < -94:
            return "Oklahoma"
        elif lat > 32 and lat < 35 and lon < -117:
            return "California"
        elif lat > 29 and lat < 32 and lon > -95 and lon < -90:
            return "Louisiana"
        elif lat > 25 and lat < 29 and lon > -100:
            return "Texas"
        elif lat < 27 and lon > -82:
            return "Florida"
        else:
            return "Central US"

    df_nodes['location'] = df_nodes.apply(
        lambda row: get_location_name(row['latitude'], row['longitude']), axis=1
    )

    # 3. Save results
    output_csv = 'outputs/node_coordinates.csv'
    df_nodes.to_csv(output_csv, index=False)
    print(f"\nResults saved: {output_csv}")

    # Display first few results
    print("\nConversion results for first 5 nodes:")
    print("-" * 70)
    for idx, row in df_nodes.head().iterrows():
        print(f"Node {int(row['node_id']):3d} - "
              f"Pixel: ({row['x']:3.0f}, {row['y']:3.0f}) → "
              f"Coords: ({row['latitude']:7.4f}°N, {-row['longitude']:7.4f}°W)")

    # 4. Generate map visualization
    print("\nGenerating Folium map...")

    # Calculate map center (US center)
    center_lat = df_nodes['latitude'].mean()
    center_lon = df_nodes['longitude'].mean()

    # Create map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        tiles='OpenStreetMap'
    )

    # Add edges (connection lines)
    if df_edges is not None:
        print(f"   Adding {len(df_edges)} edges...")
        for idx, edge in df_edges.iterrows():
            node_from = int(edge['node_from'])
            node_to = int(edge['node_to'])

            # Get coordinates of both nodes
            from_node = df_nodes[df_nodes['node_id'] == node_from].iloc[0]
            to_node = df_nodes[df_nodes['node_id'] == node_to].iloc[0]

            # Draw connection line
            folium.PolyLine(
                locations=[
                    [from_node['latitude'], from_node['longitude']],
                    [to_node['latitude'], to_node['longitude']]
                ],
                color='blue',
                weight=2,
                opacity=0.6,
                popup=f"Edge {int(edge['edge_id'])}: Node {node_from} <-> Node {node_to}<br>"
                      f"Weight: {edge['weight_pixels']:.0f} pixels"
            ).add_to(m)

    # Add node markers (after edges, so nodes appear on top)
    for idx, row in df_nodes.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=8,
            popup=f"Node {int(row['node_id'])}<br>"
                  f"Pixel: ({row['x']:.0f}, {row['y']:.0f})<br>"
                  f"Coords: ({row['latitude']:.4f}, {row['longitude']:.4f})",
            color='darkred',
            fill=True,
            fillColor='red',
            fillOpacity=0.8,
            weight=2
        ).add_to(m)

    # Save map
    output_html = 'outputs/result_map.html'
    m.save(output_html)
    print(f"   Map saved: {output_html}")

    # 5. Display network topology structure
    print("\n" + "=" * 70)
    print("Network Topology Structure")
    print("=" * 70)

    # Build adjacency list
    adjacency = defaultdict(list)
    if df_edges is not None:
        for _, edge in df_edges.iterrows():
            node_from = int(edge['node_from'])
            node_to = int(edge['node_to'])
            weight = edge['weight_pixels']
            adjacency[node_from].append((node_to, weight))
            adjacency[node_to].append((node_from, weight))

    # Display each node and its connections
    print("\nNode Details:")
    print("-" * 70)
    for _, node in df_nodes.iterrows():
        node_id = int(node['node_id'])
        location = node['location']
        lat = node['latitude']
        lon = node['longitude']

        print(f"\nNode {node_id} ({location})")
        print(f"   Location: {lat:.4f}°N, {-lon:.4f}°W")

        if node_id in adjacency:
            print(f"   Connected to:")
            for neighbor, weight in sorted(adjacency[node_id]):
                neighbor_loc = df_nodes[df_nodes['node_id'] == neighbor].iloc[0]['location']
                print(f"      → Node {neighbor} ({neighbor_loc}) - Weight: {weight:.0f} pixels")
        else:
            print(f"   No connections")

    # ASCII topology diagram
    print("\n" + "-" * 70)
    print("Network Topology Diagram:")
    print("-" * 70)
    print()

    # Find node with highest degree (hub node)
    node_degrees = {node_id: len(neighbors) for node_id, neighbors in adjacency.items()}
    if node_degrees:
        center_node = max(node_degrees, key=node_degrees.get)
        center_loc = df_nodes[df_nodes['node_id'] == center_node].iloc[0]['location']

        # Display topology structure
        visited_edges = set()
        for node_id in sorted(df_nodes['node_id'].values):
            node_id = int(node_id)
            location = df_nodes[df_nodes['node_id'] == node_id].iloc[0]['location']

            if node_id == center_node:
                print(f"Node {node_id} ({location}) ⭐ Hub Node")
                if node_id in adjacency:
                    for i, (neighbor, weight) in enumerate(sorted(adjacency[node_id])):
                        edge_key = tuple(sorted([node_id, neighbor]))
                        if edge_key not in visited_edges:
                            neighbor_loc = df_nodes[df_nodes['node_id'] == neighbor].iloc[0]['location']
                            if i == len(adjacency[node_id]) - 1:
                                print(f"  └─ Node {neighbor} ({neighbor_loc}) [{weight:.0f}px]")
                            else:
                                print(f"  ├─ Node {neighbor} ({neighbor_loc}) [{weight:.0f}px]")
                            visited_edges.add(edge_key)
            elif node_id in adjacency and node_id not in [n for n, _ in adjacency.get(center_node, [])]:
                print(f"Node {node_id} ({location})")
                for neighbor, weight in sorted(adjacency[node_id]):
                    edge_key = tuple(sorted([node_id, neighbor]))
                    if edge_key not in visited_edges:
                        neighbor_loc = df_nodes[df_nodes['node_id'] == neighbor].iloc[0]['location']
                        print(f"  └─ Node {neighbor} ({neighbor_loc}) [{weight:.0f}px]")
                        visited_edges.add(edge_key)

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - {output_csv}")
    print(f"  - {output_html}")
    print(f"\nView map: open {output_html}")

if __name__ == "__main__":
    main()
