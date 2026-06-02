import json
from pathlib import Path

import matplotlib.pyplot as plt


HISTORY_FILE = "outputs/logs/train_history_500partial.json"
OUTPUT_DIR = "assets/figures"


with open(HISTORY_FILE, "r") as f:
    history = json.load(f)

print(f"Loaded {len(history)} epochs from {HISTORY_FILE}")

epochs = [row["epoch"] for row in history]
train_losses = [row["train_loss"] for row in history]
val_losses = [row["val_loss"] for row in history]
val_dice = [row["val_dice"] for row in history]
val_iou = [row["val_iou"] for row in history]
precision = [row["precision"] for row in history]
recall = [row["recall"] for row in history]

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Loss curve
plt.figure(figsize=(8, 5))
plt.plot(epochs, train_losses, label="Train loss")
plt.plot(epochs, val_losses, label="Validation loss")
plt.title("OrbitalVision Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

loss_output_path = f"{OUTPUT_DIR}/loss_curve.png"
plt.savefig(loss_output_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"Saved {loss_output_path}")

# Validation Dice / IoU curve
plt.figure(figsize=(8, 5))
plt.plot(epochs, val_dice, label="Validation Dice")
plt.plot(epochs, val_iou, label="Validation IoU")
plt.title("OrbitalVision Validation Segmentation Metrics")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

metrics_output_path = f"{OUTPUT_DIR}/validation_metrics_curve.png"
plt.savefig(metrics_output_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"Saved {metrics_output_path}")

# Precision / Recall curve
plt.figure(figsize=(8, 5))
plt.plot(epochs, precision, label="Precision")
plt.plot(epochs, recall, label="Recall")
plt.title("OrbitalVision Precision and Recall")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

pr_output_path = f"{OUTPUT_DIR}/precision_recall_curve.png"
plt.savefig(pr_output_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"Saved {pr_output_path}")