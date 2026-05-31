"""
1. Load the checkpoint
2. Recreate TinyUNet
3. Load model weights
4. Load one image/mask pair
5. Run inference
6. Convert logits → probabilities
7. Threshold probabilities → predicted mask
8. Compute metrics if mask exists
9. Save a 4-panel visual:
   input | ground truth | heatmap | predicted mask
   """

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from dataset import BuildingDataset
from model import TinyUNet
from pathlib import Path
from metrics import segmentation_metrics