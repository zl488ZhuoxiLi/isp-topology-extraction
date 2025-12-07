# Troubleshooting Guide 🔧

Common issues and solutions for the Image-to-Graph pipeline.

## Table of Contents
- [Installation Issues](#installation-issues)
- [Training Problems](#training-problems)
- [Inference Issues](#inference-issues)
- [Graph Extraction Problems](#graph-extraction-problems)
- [Performance Issues](#performance-issues)
- [GPU/CUDA Issues](#gpucuda-issues)

---

## Installation Issues

### ❌ Problem: `pip install` fails for segmentation-models-pytorch

**Error:**
```
ERROR: Could not find a version that satisfies the requirement segmentation-models-pytorch
```

**Solution:**
```bash
# Try installing with specific version
pip install segmentation-models-pytorch==0.3.3

# Or install from source
pip install git+https://github.com/qubvel/segmentation_models.pytorch
```

### ❌ Problem: OpenCV import error

**Error:**
```
ImportError: libGL.so.1: cannot open shared object file
```

**Solution (Linux):**
```bash
sudo apt-get update
sudo apt-get install libgl1-mesa-glx

# Alternative: use headless version
pip install opencv-python-headless
```

**Solution (Docker):**
```dockerfile
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0
```

### ❌ Problem: PyTorch CUDA version mismatch

**Solution:**
```bash
# Check CUDA version
nvidia-smi

# Install matching PyTorch (example for CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## Training Problems

### ❌ Problem: Loss not decreasing

**Symptoms:**
- Loss stays high (>0.5) after many epochs
- Validation loss similar to training loss

**Solutions:**

1. **Check data loading:**
```python
# Verify data looks correct
import matplotlib.pyplot as plt

images, masks, _, _ = generator.generate_dataset(5)
for i in range(5):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(images[i])
    plt.subplot(1, 2, 2)
    plt.imshow(masks[i], cmap='tab10', vmin=0, vmax=2)
    plt.show()
```

2. **Reduce learning rate:**
```python
trainer.train(train_loader, val_loader, epochs=50, lr=1e-5)  # Lower LR
```

3. **Increase training data:**
```python
NUM_TRAIN = 500  # Instead of 200
```

4. **Check class balance:**
```python
# See if mask has all classes
import numpy as np
for mask in train_masks[:10]:
    print(f"Classes present: {np.unique(mask)}")
```

### ❌ Problem: Model overfitting

**Symptoms:**
- Training loss decreases but validation loss increases
- Large gap between train and validation loss

**Solutions:**

1. **Add data augmentation:**
```python
dataset = GraphSegmentationDataset(train_images, train_masks, augment=True)
```

2. **Add dropout:**
```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
    decoder_dropout=0.2  # Add dropout
)
```

3. **Reduce model capacity:**
```python
# Use smaller encoder
model = smp.Unet(
    encoder_name="resnet18",  # Instead of resnet34
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
```

4. **Add L2 regularization:**
```python
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
```

### ❌ Problem: Out of memory during training

**Error:**
```
CUDA out of memory
```

**Solutions:**

1. **Reduce batch size:**
```python
BATCH_SIZE = 2  # Instead of 8
```

2. **Reduce image size:**
```python
IMG_SIZE = 256  # Instead of 512
```

3. **Use gradient accumulation:**
```python
accumulation_steps = 4

for i, (images, masks) in enumerate(dataloader):
    outputs = model(images)
    loss = criterion(outputs, masks) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

4. **Use mixed precision training:**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    outputs = model(images)
    loss = criterion(outputs, masks)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## Inference Issues

### ❌ Problem: Poor predictions on real images

**Symptoms:**
- Model works on synthetic data but fails on real images
- Many false positives/negatives

**Solutions:**

1. **Fine-tune on real data:**
```python
# Generate synthetic data
synthetic_imgs, synthetic_masks, _, _ = generator.generate_dataset(100)

# Load real annotated data
real_imgs, real_masks = load_real_data()

# Combine
all_images = synthetic_imgs + real_imgs
all_masks = synthetic_masks + real_masks

# Train with combined data
```

2. **Adjust synthetic data to match real images:**
```python
generator = SyntheticGraphGenerator(
    img_size=512,
    node_radius=12,  # Match your real images
    edge_width=6,    # Match your real images
)

# Add noise/blur to synthetic images
import cv2
img = cv2.GaussianBlur(img, (5, 5), 0)
img = np.clip(img + np.random.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
```

3. **Use test-time augmentation:**
```python
def predict_with_tta(model, image):
    predictions = []
    
    # Original
    pred = model(image)
    predictions.append(pred)
    
    # Flipped
    pred_flip = model(torch.flip(image, dims=[3]))
    predictions.append(torch.flip(pred_flip, dims=[3]))
    
    # Average predictions
    return torch.stack(predictions).mean(dim=0)
```

### ❌ Problem: Model file not found

**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'best_model.pth'
```

**Solution:**
```python
import os

# Check if model exists
if not os.path.exists('best_model.pth'):
    print("Model not found! Train first:")
    print("  python image_to_graph_pipeline.py")
else:
    # Load model
    inference = GraphSegmentationInference('best_model.pth')
```

---

## Graph Extraction Problems

### ❌ Problem: No nodes detected

**Symptoms:**
- `num_nodes = 0` in output
- Empty graph

**Solutions:**

1. **Check mask prediction:**
```python
import matplotlib.pyplot as plt

mask = inference.predict(image)
plt.imshow(mask, cmap='tab10', vmin=0, vmax=2)
plt.colorbar()
plt.title("Check if nodes (class=2) are present")
plt.show()

print(f"Classes in mask: {np.unique(mask)}")
print(f"Pixels with class 2: {(mask == 2).sum()}")
```

2. **Lower node detection threshold:**
```python
from skimage.measure import label, regionprops

node_mask = (mask == 2).astype(np.uint8)

# Apply morphological operations to connect fragments
from skimage.morphology import dilation, disk
node_mask = dilation(node_mask, disk(3))

labeled = label(node_mask)
regions = regionprops(labeled, min_area=10)  # Lower minimum area
```

3. **Visualize intermediate steps:**
```python
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(image)
axes[0].set_title("Original")

axes[1].imshow(mask == 2)
axes[1].set_title("Node Mask (raw)")

node_mask_dilated = dilation((mask == 2).astype(np.uint8), disk(3))
axes[2].imshow(node_mask_dilated)
axes[2].set_title("Node Mask (dilated)")

labeled = label(node_mask_dilated)
axes[3].imshow(labeled, cmap='nipy_spectral')
axes[3].set_title(f"Connected Components ({labeled.max()})")

plt.show()
```

### ❌ Problem: Too many false edges

**Symptoms:**
- Graph is fully connected
- Many incorrect edges

**Solutions:**

1. **Use stricter connectivity:**
```python
extractor = GraphExtractor()
graph = extractor.build_graph(
    node_centers, 
    skeleton, 
    max_distance=30  # Reduce from 50
)
```

2. **Use skeleton connectivity:**
```python
def better_edge_detection(nodes, skeleton):
    """Check actual skeleton paths between nodes"""
    from scipy.ndimage import distance_transform_edt
    
    G = nx.Graph()
    for i, (y, x) in enumerate(nodes):
        G.add_node(i, pos=(x, y))
    
    # For each pair, check if skeleton connects them
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            if skeleton_path_exists(nodes[i], nodes[j], skeleton):
                G.add_edge(i, j)
    
    return G

def skeleton_path_exists(node1, node2, skeleton, max_path_length=200):
    """Check if skeleton path exists between two nodes"""
    from skimage.graph import route_through_array
    
    start = tuple(node1.astype(int))
    end = tuple(node2.astype(int))
    
    try:
        # Find path through skeleton
        path, cost = route_through_array(
            ~skeleton.astype(bool),  # Invert: skeleton=0, background=1
            start, end
        )
        return len(path) < max_path_length
    except:
        return False
```

### ❌ Problem: Wrong node positions

**Symptoms:**
- Nodes appear in wrong locations
- Nodes overlap edges instead of centers

**Solution:**

1. **Use better centroid calculation:**
```python
from skimage.measure import label, regionprops

node_mask = (mask == 2).astype(np.uint8)
labeled = label(node_mask)
regions = regionprops(labeled)

# Use weighted centroid
node_centers = []
for region in regions:
    # Use centroid (center of mass)
    cy, cx = region.centroid
    
    # Or use bounding box center
    minr, minc, maxr, maxc = region.bbox
    cy = (minr + maxr) / 2
    cx = (minc + maxc) / 2
    
    node_centers.append([cy, cx])
```

2. **Filter small regions:**
```python
regions = regionprops(labeled)
node_centers = [
    region.centroid 
    for region in regions 
    if region.area > 20  # Minimum area threshold
]
```

---

## Performance Issues

### ❌ Problem: Inference is too slow

**Solutions:**

1. **Use GPU:**
```python
inference = GraphSegmentationInference('best_model.pth', device='cuda')
```

2. **Batch processing:**
```python
def batch_predict(images, model, batch_size=8):
    results = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_tensor = torch.stack([
            torch.FloatTensor(img.transpose(2, 0, 1) / 255.0)
            for img in batch
        ]).to(device)
        
        with torch.no_grad():
            preds = model(batch_tensor).argmax(dim=1).cpu().numpy()
        results.extend(preds)
    
    return results
```

3. **Use smaller model:**
```python
model = smp.Unet(
    encoder_name="mobilenet_v2",  # Much faster
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
```

4. **Enable TorchScript:**
```python
model = torch.jit.script(model)
torch.jit.save(model, 'model_scripted.pt')
```

---

## GPU/CUDA Issues

### ❌ Problem: CUDA not available

**Check:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"PyTorch version: {torch.__version__}")
```

**Solution:**
```bash
# Reinstall PyTorch with CUDA support
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### ❌ Problem: GPU memory fragmentation

**Solution:**
```python
import torch

# Clear cache
torch.cuda.empty_cache()

# Or restart Python kernel
```

---

## Still Having Issues?

### Debug Checklist

- [ ] Verify all dependencies are installed correctly
- [ ] Check that training data looks correct (visualize samples)
- [ ] Confirm model file exists and loads without errors
- [ ] Test on synthetic data first before real images
- [ ] Check that GPU is being used (if available)
- [ ] Verify input images are in correct format (RGB, proper size)
- [ ] Look at intermediate outputs (masks, skeletons, nodes)

### Getting Help

1. **Check the example scripts** in this package
2. **Run quickstart.py** to verify basic functionality
3. **Enable debug mode:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

4. **Create a minimal reproduction:**
```python
# Simplest possible test
from image_to_graph_pipeline import SyntheticGraphGenerator

generator = SyntheticGraphGenerator()
img, mask, graph, pos = generator.generate_sample()

print(f"Image shape: {img.shape}")
print(f"Mask shape: {mask.shape}")
print(f"Mask classes: {np.unique(mask)}")
print(f"Graph nodes: {graph.number_of_nodes()}")
print(f"Graph edges: {graph.number_of_edges()}")
```

---

**Remember:** Most issues can be resolved by:
1. Checking data quality and format
2. Adjusting hyperparameters
3. Using appropriate hardware resources
4. Testing on simple examples first

Good luck! 🚀
