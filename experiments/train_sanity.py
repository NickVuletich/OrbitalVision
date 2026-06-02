import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import BuildingDataset
from src.model import TinyUNet

dataset = BuildingDataset(
    image_dir="data/raw/archive/png/train",
    mask_dir="data/raw/archive/png/train_labels",
    image_size=256,
)

loader = DataLoader(dataset, batch_size=2, shuffle=True)

model = TinyUNet()
model.train()

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for batch_idx, (images, masks) in enumerate(loader):
    logits = model(images)
    loss = loss_fn(logits, masks)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"batch {batch_idx} | loss: {loss.item():.4f}")
    print("images:", images.shape)
    print("masks:", masks.shape)
    print("logits:", logits.shape)

    if batch_idx == 2:
        break
