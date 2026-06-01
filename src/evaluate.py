import torch
from dataset import BuildingDataset
from model import TinyUNet
from metrics import segmentation_metrics

CHECKPOINT_FILE = "outputs/checkpoints/tiny_unet_best_500partial.pt"
checkpoint = torch.load(CHECKPOINT_FILE)

MODEL_WEIGHTS = checkpoint["model_state_dict"]
THRESHOLD = checkpoint["threshold"]
IMAGE_SIZE = checkpoint["image_size"]

model = TinyUNet()
model.load_state_dict(MODEL_WEIGHTS)
model.eval()

dataset = BuildingDataset(
    image_dir="data/raw/archive/png/test",
    mask_dir="data/raw/archive/png/test_labels",
    image_size=IMAGE_SIZE,
)

total_iou = 0
total_dice = 0
total_precision = 0
total_recall = 0
total_pred_ratio = 0
total_mask_ratio = 0

for element in range(len(dataset)):
    image, mask = dataset[element]
    image_batch = image.unsqueeze(0)
    mask_batch = mask.unsqueeze(0)

    #print(f"Batch Shape: {image_batch.size()}")


    with torch.no_grad():
        logits = model(image_batch)
        prob = torch.sigmoid(logits)
        pred = prob > THRESHOLD

        metrics = segmentation_metrics(pred, mask_batch)

        total_iou+= metrics["iou"]
        total_dice += metrics["dice"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]

        total_pred_ratio += pred.float().mean().item()
        total_mask_ratio += mask_batch.float().mean().item()

average_iou = total_iou / len(dataset)
average_dice = total_dice / len(dataset)
average_precision = total_precision / len(dataset)
average_recall = total_recall / len(dataset)
average_pred_ratio = total_pred_ratio / len(dataset)
average_mask_ratio = total_mask_ratio / len(dataset)

print("Final Test Results")
print(f"Test Samples: {len(dataset)}")
print(f"Test IoU: {average_iou:.4f}")
print(f"Test Dice: {average_dice:.4f}")
print(f"Test precision: {average_precision:.4f}")
print(f"Test recall: {average_recall:.4f}")
print(f"Pred positive ratio: {average_pred_ratio:.4f}")
print(f"Mask positive ratio: {average_mask_ratio:.4f}")
