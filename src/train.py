
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import BuildingDataset
from model import TinyUNet
from metrics import segmentation_metrics

IMAGE_SIZE = 256
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
NUM_EPOCHS = 1
THRESHOLD = 0.3

# Dataset
train_dataset = BuildingDataset(
    image_dir = "data/raw/archive/png/train",
    mask_dir = "data/raw/archive/png/train_labels",
    image_size =IMAGE_SIZE,
)
val_dataset = BuildingDataset(
    image_dir = "data/raw/archive/png/val",
    mask_dir = "data/raw/archive/png/val_labels",
    image_size = IMAGE_SIZE,
)

#print("train samples:", len(train_dataset))
#print("val samples:", len(val_dataset))

# Dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size = BATCH_SIZE,
    shuffle = True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size = BATCH_SIZE,
    shuffle = False,
)

#images, masks = next(iter(train_loader))

#print("train batch images:", images.shape)
#print("train batch masks:", masks.shape)

model = TinyUNet()

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

for epoch in range(NUM_EPOCHS):
   model.train()
   total_train_loss = 0

   for images, masks in train_loader:
      logits = model(images)
      loss = loss_fn(logits, masks)

      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      total_train_loss += loss.item()

   avg_train_loss = total_train_loss / len(train_loader)

print(
    f"epoch {epoch + 1}/{NUM_EPOCHS} | "
    f"train loss: {avg_train_loss:.4f}"
)

total_val_loss = 0
total_iou = 0
total_dice = 0
total_precision = 0
total_recall = 0
    
"""
1. model.eval()
2. total_val_loss = 0
3. metric totals = 0
4. with torch.no_grad():
      loop through val_loader
      get logits
      compute val loss
      sigmoid logits -> probs
      threshold probs -> preds
      compute metrics
      add everything to totals
5. average val loss and metrics
6. print train + val results
"""