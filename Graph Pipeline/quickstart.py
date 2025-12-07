"""
QUICK START - Image-to-Graph Pipeline
======================================

This is a minimal script to get you started immediately.
It generates synthetic data, trains a model, and tests it.

Run this first to verify everything works!
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import networkx as nx
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from tqdm import tqdm
import random
import os

print("=" * 70)
print(" QUICK START: Image-to-Graph Segmentation")
print("=" * 70)
print("\nThis will train a small model on synthetic data (~5 minutes)")
print("Perfect for testing before running the full pipeline!\n")

# Check device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# ============================================================
# 1. Generate ONE synthetic sample to visualize
# ============================================================
print("\n[Step 1/5] Generating synthetic graph image...")

def generate_sample(img_size=256):
    """Quick synthetic graph generator"""
    image = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    
    # Random graph
    G = nx.random_geometric_graph(10, 0.35)
    pos = nx.get_node_attributes(G, 'pos')
    
    # Scale positions
    scaled_pos = {}
    for node, (x, y) in pos.items():
        sx = int(x * (img_size - 60) + 30)
        sy = int(y * (img_size - 60) + 30)
        scaled_pos[node] = (sx, sy)
    
    # Draw edges
    for (n1, n2) in G.edges():
        pt1, pt2 = scaled_pos[n1], scaled_pos[n2]
        cv2.line(image, pt1, pt2, (0, 0, 0), 3)
        cv2.line(mask, pt1, pt2, 1, 3)
    
    # Draw nodes
    for node, (x, y) in scaled_pos.items():
        cv2.circle(image, (x, y), 6, (255, 0, 0), -1)
        cv2.circle(image, (x, y), 6, (0, 0, 0), 1)
        cv2.circle(mask, (x, y), 6, 2, -1)
    
    return image, mask

# Generate and show sample
sample_img, sample_mask = generate_sample()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(sample_img)
axes[0].set_title("Sample Synthetic Image")
axes[0].axis('off')
axes[1].imshow(sample_mask, cmap='tab10', vmin=0, vmax=2)
axes[1].set_title("Ground Truth Mask\n0=BG, 1=Edge, 2=Node")
axes[1].axis('off')
plt.tight_layout()

os.makedirs('outputs', exist_ok=True)
plt.savefig('outputs/sample_data.png', dpi=150, bbox_inches='tight')
print("✓ Sample saved to 'sample_data.png'")
plt.close()

# ============================================================
# 2. Generate training dataset (small for quick testing)
# ============================================================
print("\n[Step 2/5] Generating training data (50 samples)...")

train_images = []
train_masks = []

for _ in tqdm(range(50)):
    img, mask = generate_sample()
    train_images.append(img)
    train_masks.append(mask)

print(f"✓ Generated {len(train_images)} training samples")

# ============================================================
# 3. Create dataset and dataloader
# ============================================================
print("\n[Step 3/5] Creating dataset...")

class SimpleDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        mask = self.masks[idx]
        return torch.FloatTensor(image), torch.LongTensor(mask)

dataset = SimpleDataset(train_images, train_masks)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
print("✓ Dataset ready")

# ============================================================
# 4. Create and train model (FAST training - 10 epochs)
# ============================================================
print("\n[Step 4/5] Training model (10 epochs, ~3-5 minutes)...")

model = smp.Unet(
    encoder_name="resnet18",  # Smaller for speed
    encoder_weights=None,      # Faster initialization
    in_channels=3,
    classes=3,
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training loop
losses = []
model.train()

for epoch in range(10):
    epoch_loss = 0
    
    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(dataloader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/10 - Loss: {avg_loss:.4f}")

print("✓ Training complete!")

# Save model
torch.save(model.state_dict(), 'outputs/quickstart_model.pth')
print("✓ Model saved as 'quickstart_model.pth'")

# ============================================================
# 5. Test on a new sample
# ============================================================
print("\n[Step 5/5] Testing on new sample...")

# Generate test image
test_img, test_mask_gt = generate_sample()

# Predict
model.eval()
with torch.no_grad():
    img_tensor = torch.FloatTensor(test_img.transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)
    output = model(img_tensor)
    pred_mask = output.argmax(dim=1).cpu().numpy()[0]

# Calculate accuracy
accuracy = (pred_mask == test_mask_gt).mean() * 100

# Visualize results
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].imshow(test_img)
axes[0].set_title("Input Image")
axes[0].axis('off')

axes[1].imshow(test_mask_gt, cmap='tab10', vmin=0, vmax=2)
axes[1].set_title("Ground Truth")
axes[1].axis('off')

axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=2)
axes[2].set_title(f"Prediction\nAccuracy: {accuracy:.1f}%")
axes[2].axis('off')

plt.tight_layout()
plt.savefig('outputs/quickstart_results.png', dpi=150, bbox_inches='tight')
print("✓ Results saved to 'quickstart_results.png'")
plt.close()

# Plot training curve
plt.figure(figsize=(8, 5))
plt.plot(losses, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Progress')
plt.grid(True, alpha=0.3)
plt.savefig('outputs/quickstart_training.png', dpi=150, bbox_inches='tight')
print("✓ Training curve saved to 'quickstart_training.png'")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 70)
print(" QUICK START COMPLETE! ✓")
print("=" * 70)
print(f"""
Summary:
  • Trained on 50 synthetic samples
  • Final accuracy: {accuracy:.1f}%
  • Model saved: quickstart_model.pth
  
Files created:
  📊 sample_data.png - Example training data
  📈 quickstart_training.png - Training curve
  🎯 quickstart_results.png - Test predictions
  💾 quickstart_model.pth - Trained model
  
Next Steps:
  1. For better results, run the full pipeline:
     → python image_to_graph_pipeline.py
     
  2. For inference on new images:
     → python inference.py
     
  3. See README.md for detailed documentation
""")
print("=" * 70)
