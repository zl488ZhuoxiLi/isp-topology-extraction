# ECE-558-NETWORK-TOPOLOGY-EXTRACTION

Network Topology Geographic Mapper - Converts network topology node pixel coordinates to real-world geographic coordinates and generates interactive visualizations.

## Overview

This tool maps nodes from network topology diagrams (images) to actual GPS coordinates using polynomial transformation. It outputs both CSV data and interactive HTML maps showing network infrastructure locations.

## Features

- Polynomial coordinate transformation (8.15 km average accuracy)
- Batch node processing
- Edge/link visualization
- Interactive Folium maps
- Network topology analysis

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
cd topology_mapping
python3 main.py
```

Output files:
- `outputs/node_coordinates.csv` - Geographic coordinates
- `outputs/result_map.html` - Interactive map

## Input Format

### nodes.csv
```csv
node_id,x,y
0,311,172
1,206,179
```

### edges.csv
```csv
edge_id,node_from,node_to,weight_pixels
1,0,2,100
2,0,3,118
```

### reference_points.csv
```csv
city,pixel_x,pixel_y,latitude,longitude
New York,435,186,40.7143,-74.0060
Chicago,326,194,41.8818,-87.6232
```

## Method

The tool uses 2nd-degree polynomial regression fitted on 7 reference cities to transform pixel coordinates to latitude/longitude. This approach handles map projection distortions better than simple affine or perspective transforms.

Reference cities: New York, Chicago, Seattle, Los Angeles, Miami, Denver, New Orleans

## Project Structure

```
topology_mapping/
├── main.py                    # Main script
├── coordinate_converter.py    # Transformation functions
├── config/
│   └── reference_points.csv   # Reference city coordinates
├── data/
│   ├── nodes.csv              # Node pixel coordinates
│   ├── edges.csv              # Network connections
│   └── basemap.png            # Source topology map
└── outputs/
    ├── node_coordinates.csv   # Output coordinates
    └── result_map.html        # Interactive map
```

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Folium
- scikit-learn
- scipy

## Accuracy

Average error: 8.15 km (validated against 7 reference cities)

Best accuracy: Seattle (1.10 km)
Worst accuracy: Chicago (18.33 km)
