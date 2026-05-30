
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import BuildingDataset
from model import TinyUNet
from metrics import segmentation_metrics

IMAGE_SIZE = 256
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
NUM_EPOCHS = 5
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

print("train samples:", len(train_dataset))
print("val samples:", len(val_dataset))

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

    model.eval()
    total_dice = 0
    total_precision = 0
    total_recall = 0
    total_val_loss = 0
    total_iou = 0

    with torch.no_grad():
       for images, masks in val_loader:
          logits = model(images)
          val_loss = loss_fn(logits, masks)

          probs = torch.sigmoid(logits)
          preds = probs > THRESHOLD

          metrics = segmentation_metrics(preds, masks)
          total_val_loss += val_loss.item()
          total_iou += metrics["iou"]
          total_dice += metrics["dice"]
          total_precision += metrics["precision"]
          total_recall += metrics["recall"]

    average_val_loss = total_val_loss / len(val_loader)
    average_iou = total_iou / len(val_loader)
    average_dice = total_dice / len(val_loader)
    average_precision = total_precision / len(val_loader)
    average_recall = total_recall / len(val_loader)
   

    print(
       f"epoch {epoch + 1}/{NUM_EPOCHS} | "
       f"train loss: {avg_train_loss:.4f} | "
       f"val loss: {average_val_loss:.4f} | "
       f"val iou: {average_iou:.4f} | "
       f"val dice: {average_dice:.4f} | "
       f"precision: {average_precision:.4f} | "
       f"recall: {average_recall:.4f}"
    )

