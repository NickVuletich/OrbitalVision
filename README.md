# OrbitalVision

Experiment: Overfit batch 0 for 1000 steps, evaluate on batch 1

Overfit loss:
0.6856 -> 0.1155

New batch loss:
0.2870

New batch metrics at threshold 0.5:
IoU: 0.2017
Dice: 0.3357
Precision: 0.5822
Recall: 0.2358

Interpretation:
The model transfers some building-detection behavior to the new batch, but underpredicts building pixels. Precision is moderate, recall is low. This suggests the model is conservative, likely due to class imbalance and limited training.