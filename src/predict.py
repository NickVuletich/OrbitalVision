import torch
import matplotlib.pyplot as plt
from dataset import BuildingDataset
from model import TinyUNet
from pathlib import Path
from metrics import segmentation_metrics
import random

CHECKPOINT_FILE = "outputs/checkpoints/tiny_unet_best_500partial.pt"

checkpoint = torch.load(CHECKPOINT_FILE)

IMAGE_SIZE = checkpoint["image_size"]
THRESHOLD = checkpoint["threshold"]     # Comes from the trained model
MODEL_WEIGHTS = checkpoint["model_state_dict"]
SPLIT = "test"


print("Checkpoint Prints")
print(
    f"Epochs: {checkpoint['epoch']}",
    f"Best val dice: {checkpoint['best_val_dice']:.4f}",
    f"Image Size: {checkpoint['image_size']}",
    f"Threshold: {checkpoint['threshold']}",
    f"Model Name: {checkpoint['model_name']}"
      )

model = TinyUNet()
model.load_state_dict(MODEL_WEIGHTS)
model.eval()

dataset = BuildingDataset(
    image_dir=f"data/raw/archive/png/{SPLIT}",
    mask_dir=f"data/raw/archive/png/{SPLIT}_labels",
    image_size=IMAGE_SIZE,
)

IMAGE_NUM = random.randrange(len(dataset))
print(f"Selected {SPLIT} sample index: {IMAGE_NUM}")

image, mask = dataset[IMAGE_NUM]
print(f"Image Shape: {image.size()}")
print(f"Mask Shape: {mask.size()}")

image_batch = image.unsqueeze(0)
mask_batch = mask.unsqueeze(0)

print(f"Batch Shape: {image_batch.size()}")

with torch.no_grad():
    logits = model(image_batch)
    prob = torch.sigmoid(logits)
    pred = prob > THRESHOLD

    print(f"Logits Shape: {logits.size()}")
    print(f"Probability Min: {prob.min():.4f} | Probability Max: {prob.max():.4f} | Probability Mean: {prob.mean():.4f}")
    print(f"Prediction positive ratio: {pred.float().mean().item():.4f}")
    print(f"Target Positive ratio: {mask_batch.float().mean().item():.4f}")

    metrics = segmentation_metrics(pred, mask_batch)

    for name, value in metrics.items():
        print(f"{name}, {value:.4f}")

    image_to_show = image.permute(1, 2, 0).detach().cpu()

    true_mask = mask[0].detach().cpu()
    prob_map = prob[0, 0].detach().cpu()
    pred_mask = pred[0, 0].detach().cpu()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(image_to_show)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(true_mask, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(prob_map, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("Probability Heatmap")
    axes[2].axis("off")

    axes[3].imshow(pred_mask, cmap="gray")
    axes[3].set_title("Predicted Mask")
    axes[3].axis("off")

    Path("outputs/figures").mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    output_path = f"outputs/figures/predict_{SPLIT}_sample_{IMAGE_NUM}.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved prediction figure to: {output_path}")
    plt.show()
