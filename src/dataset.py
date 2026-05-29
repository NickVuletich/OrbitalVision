from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import torch

"""
1. Store image_dir
2. Store mask_dir
3. Find all image paths
4. Return length
5. Given an index:
   - get image path
   - build matching mask path
   - open image as RGB
   - open mask as grayscale
   - convert both to tensors eventually
"""

class BuildingDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=256):
        self.image_size = image_size
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_paths = sorted(self.image_dir.glob("*.png"))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_dir / image_path.name

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}: {mask_path}")

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        image = np.array(image)
        mask = np.array(mask)

        image = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0
        mask = torch.from_numpy(mask).float() / 255.0
        mask = mask.unsqueeze(0)

        return image, mask
    

if __name__ == "__main__":

    dataset = BuildingDataset(
        image_dir="data/raw/archive/png/train",
        mask_dir="data/raw/archive/png/train_labels",
    )

    print(len(dataset))

    image, mask = dataset[0]

    print(type(image))
    print(type(mask))
    print(image.shape)
    print(mask.shape)
    print(image.min(), image.max())
    print(torch.unique(mask))