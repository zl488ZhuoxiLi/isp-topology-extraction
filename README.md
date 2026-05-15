# ISP Network Topology Extraction

> Automated extraction of ISP network topology from map images · Duke ECE 514 / Advance Computer Networks · Fall 2025

This project recovers the physical graph structure of ISP backbone networks from publicly available topology map images — no manual annotation of real networks required. A synthetic data pipeline trains a U-Net/ResNet-34 segmentation model to detect nodes and edges, and a polynomial GPS transformer then maps every detected node from pixel coordinates to real-world latitude/longitude.

📄 [Full paper: Advance_Computer_Networks.pdf](Advance_Computer_Networks.pdf)

---

## Screenshots / Results

| Stage | Output |
|---|---|
| Input topology map | `topology_mapping/data/basemap.png` |
| Geographic overlay | `topology_mapping/geographic_map.png` |
| Interactive HTML map | run `python main.py` → `outputs/result_map.html` |

> _Add inference result screenshots here after running the pipeline_

---

## Key Results

| Metric | Value |
|---|---|
| Node detection accuracy | **98%** |
| Edge detection accuracy | **92%** |
| Mean GPS coordinate error | **8.15 km** |
| Best city accuracy | Seattle (1.10 km) |
| Worst city accuracy | Chicago (18.33 km) |

---

## Features

| Component | Description |
|---|---|
| **Synthetic data generation** | Procedurally generates labelled network topology images (random node placement, Bézier-curved edges, map-style rendering) to train with zero real annotations |
| **U-Net / ResNet-34 segmentation** | Encoder–decoder trained on synthetic data; detects node blobs and edge paths in real ISP map images |
| **Zero-shot transfer** | Model trained entirely on synthetic data, applied directly to AT&T / Azure topology maps without fine-tuning |
| **Node & edge detection** | Post-processing pipeline extracts a clean graph (node coordinates + adjacency list) from the segmentation mask |
| **Pixel → GPS mapping** | 2nd-degree polynomial regression fitted on 7 US reference cities transforms detected pixel coordinates to lat/lon (avg 8.15 km error) |
| **Interactive visualization** | Folium HTML map overlays detected nodes and edges on a real US basemap with hover labels |

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML framework | PyTorch · torchvision |
| Model architecture | U-Net with ResNet-34 encoder (ImageNet pre-trained) |
| Image processing | OpenCV · PIL |
| Coordinate math | NumPy · scikit-learn (polynomial regression) |
| Visualization | Folium · Pandas |
| Language | Python 3.11 |

---

## Quick Start — GPS Mapping Component

The `topology_mapping/` module maps already-detected node pixel coordinates to GPS positions.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run (uses data/nodes.csv + data/edges.csv + data/basemap.png)
cd topology_mapping
python main.py
```

Outputs written to `topology_mapping/outputs/`:

| File | Description |
|---|---|
| `node_coordinates.csv` | Node ID → latitude, longitude, inferred US state |
| `result_map.html` | Interactive Folium map — open in any browser |

---

## Input Format

### `data/nodes.csv` — node pixel coordinates
```csv
node_id,x,y
0,311,172
1,206,179
```

### `data/edges.csv` — network connections
```csv
edge_id,node_from,node_to,weight_pixels
1,0,2,100
2,0,3,118
```

### `config/reference_points.csv` — GPS ground truth for calibration
```csv
city,pixel_x,pixel_y,latitude,longitude
New York,435,186,40.7143,-74.0060
Chicago,326,194,41.8818,-87.6232
```

---

## Coordinate Transformation Method

`coordinate_converter.py` fits a 2nd-degree polynomial regression on 7 US reference cities:

```
lon = f(x, y) = intercept + c₁x + c₂y + c₃x² + c₄xy + c₅y²
lat = g(x, y) = intercept + c₁x + c₂y + c₃x² + c₄xy + c₅y²
```

The polynomial model accounts for US map projection distortions that a simple affine transform cannot handle, achieving 8.15 km mean error across all 7 reference cities.

---

## Project Structure

```
514/
├── topology_mapping/
│   ├── main.py                      # entry point: load → convert → visualise
│   ├── coordinate_converter.py      # pixel-to-lat/lon polynomial model
│   ├── calculate_transform.py       # regression coefficient fitting (v1)
│   ├── calculate_transform_v2.py    # refined fitting with cross-validation
│   ├── config/
│   │   └── reference_points.csv    # 7-city GPS ground truth
│   ├── data/
│   │   ├── basemap.png             # source topology map image
│   │   ├── nodes.csv               # detected node pixel coords
│   │   └── edges.csv               # network adjacency list
│   ├── geographic_map.png          # sample output overlay
│   └── outputs/                    # generated outputs (gitignored)
│       ├── node_coordinates.csv
│       └── result_map.html
├── requirements.txt
├── Advance_Computer_Networks.pdf   # full project paper
└── README.md
```

---

## Requirements

```
numpy>=1.19.0
pandas>=1.1.0
folium>=0.12.0
scikit-learn>=0.24.0
scipy>=1.6.0
```

Install with: `pip install -r requirements.txt`

---

## Team

Duke University · ECE 514 Advanced Computer Networks · Fall 2025
