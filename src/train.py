import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from dataset import BuildingDataset
from model import TinyUNet
from metrics import segmentation_metrics
import json

IMAGE_SIZE = 256
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
NUM_EPOCHS = 500
THRESHOLD = 0.3

# Dataset
train_dataset = BuildingDataset(
    image_dir="data/raw/archive/png/train",
    mask_dir="data/raw/archive/png/train_labels",
    image_size=IMAGE_SIZE,
)
val_dataset = BuildingDataset(
    image_dir="data/raw/archive/png/val",
    mask_dir="data/raw/archive/png/val_labels",
    image_size=IMAGE_SIZE,
)

print("train samples:", len(train_dataset))
print("val samples:", len(val_dataset))

# Dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# Use to make training different
"""
# random horizontal flip
if random.random() > 0.5:
    image = TF.hflip(image)
    mask = TF.hflip(mask)

# random vertical flip
if random.random() > 0.5:
    image = TF.vflip(image)
    mask = TF.vflip(mask)
    """

model = TinyUNet()

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_val_dice = -1
history = []

Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)
Path("outputs/logs").mkdir(parents=True, exist_ok=True)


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

    if average_dice > best_val_dice:
        best_val_dice = average_dice
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "best_val_dice": best_val_dice,
                "image_size": IMAGE_SIZE,
                "threshold": THRESHOLD,
                "model_name": "TinyUNet",
            },
            "outputs/checkpoints/tiny_unet_best.pt",
        )
        print(f"saved new best checkpoint with val dice: {best_val_dice:.4f}")

    print(
        f"epoch {epoch + 1}/{NUM_EPOCHS} | "
        f"train loss: {avg_train_loss:.4f} | "
        f"val loss: {average_val_loss:.4f} | "
        f"val iou: {average_iou:.4f} | "
        f"val dice: {average_dice:.4f} | "
        f"precision: {average_precision:.4f} | "
        f"recall: {average_recall:.4f}"
    )

    history.append(
        {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": average_val_loss,
            "val_iou": average_iou,
            "val_dice": average_dice,
            "precision": average_precision,
            "recall": average_recall,
        }
    )

    with open("outputs/logs/train_history.json", "w") as f:
        json.dump(history, f, indent=2)

print(f"best val dice: {best_val_dice:.4f}")
print("best checkpoint saved to outputs/checkpoints/tiny_unet_best.pt")
