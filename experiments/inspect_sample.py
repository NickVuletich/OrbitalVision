from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

png_root = Path("data/raw/archive/png")
train_image_dir = png_root / "train"
train_mask_dir = png_root / "train_labels"

filename = "22678915_15.png"

single_train_img = train_image_dir / filename
single_train_mask = train_mask_dir / filename

image = Image.open(single_train_img).convert("RGB")
mask = Image.open(single_train_mask).convert("L")

print(image.size)
print(mask.size)

image_np = np.array(image)
mask_np = np.array(mask)

print("image array shape:", image_np.shape)
print("mask array shape:", mask_np.shape)
print("mask unique values:", np.unique(mask_np))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image_np)
axes[0].set_title("Satellite Image")
axes[0].axis("off")

axes[1].imshow(mask_np, cmap="gray")
axes[1].set_title("Building Mask")
axes[1].axis("off")

plt.tight_layout()
plt.show()

