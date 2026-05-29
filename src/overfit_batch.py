import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from dataset import BuildingDataset
from model import TinyUNet
from pathlib import Path

dataset = BuildingDataset(
    image_dir="data/raw/archive/png/train",
    mask_dir="data/raw/archive/png/train_labels",
    image_size=256,
)

loader = DataLoader(dataset, batch_size=2, shuffle=False)

model = TinyUNet()
model.train()

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

loader_iter = iter(loader)

overfit_images, overfit_masks = next(loader_iter) # batch 0
new_images, new_masks = next(loader_iter)   # batch 1



print(f"overfit mask positive ratio: {overfit_masks.mean().item():.4f}")
print(f"new mask positive ratio: {new_masks.mean().item():.4f}")

for step in range(5000):
    logits = model(overfit_images)
    loss = loss_fn(logits, overfit_masks)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 0:
        print("images:", overfit_images.shape)
        print("masks:", overfit_masks.shape)
        print("logits:", logits.shape)

    if step % 1000 == 0:
       print(f"batch iteration {step} | loss: {loss.item():.4f}")


model.eval()

with torch.no_grad():
    logits = model(new_images)
    probs = torch.sigmoid(logits)
    preds = probs > 0.5


    print("prob min:", probs.min().item())
    print("prob max:", probs.max().item())
    print("prob mean:", probs.mean().item())
    print("pred positive ratio:", preds.float().mean().item())

    image_to_show = new_images[0].permute(1, 2, 0).detach().cpu()

    true_mask = new_masks[0, 0].detach().cpu()
    prob_map = probs[0, 0].detach().cpu()
    pred_mask = preds[0, 0].detach().cpu()

    #print("image_to_show shape:", image_to_show.shape)
    #print("image min/max:", image_to_show.min().item(), image_to_show.max().item())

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
    plt.savefig("outputs/figures/generalization_after_overfit_5000.png", dpi=200, bbox_inches="tight")
    plt.show()