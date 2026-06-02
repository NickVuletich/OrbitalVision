# OrbitalVision

OrbitalVision is a PyTorch computer vision project for **satellite image segmentation**. The goal is to detect building footprints from satellite imagery using a custom U-Net-style encoder-decoder convolutional neural network.

This project was built to learn and demonstrate:

* Semantic segmentation
* Binary mask prediction
* U-Net-style architecture
* Encoder/decoder CNNs
* Skip connections
* Logits, sigmoid, and thresholding
* IoU and Dice score evaluation
* Model checkpointing
* Prediction visualization

---

## Example Prediction

The model takes a satellite image and predicts a binary building mask.

![Example building segmentation prediction](assets/figures/test_prediction_good.png)

Each prediction visualization shows:

1. Input satellite image
2. Ground truth building mask
3. Probability heatmap
4. Predicted binary mask

---

## Final Test Results

The current TinyUNet baseline was evaluated on the 10-image test split. Metrics are reported as mean per-image scores.

| Metric                   |  Score |
| ------------------------ | -----: |
| Test IoU                 | 0.5280 |
| Test Dice                | 0.6901 |
| Precision                | 0.6734 |
| Recall                   | 0.7106 |
| Predicted positive ratio | 0.1919 |
| Target positive ratio    | 0.1863 |

The predicted positive ratio and target positive ratio are close, which means the model predicts a similar overall amount of building pixels compared to the ground truth masks.

---

## Dataset

This project uses the [Massachusetts Buildings Dataset](https://www.kaggle.com/datasets/balraj98/massachusetts-buildings-dataset) from Kaggle.

The dataset contains aerial imagery of the Boston area with corresponding building footprint masks. It includes 151 total images, each originally 1500x1500 pixels. The split contains 137 training images, 4 validation images, and 10 test images. The target masks were created from rasterized building footprints from OpenStreetMap.

The dataset is not redistributed in this repository. To run the project locally, download it directly from Kaggle and place the PNG files in the expected local directory structure:

```text
data/raw/archive/png/train
data/raw/archive/png/train_labels
data/raw/archive/png/val
data/raw/archive/png/val_labels
data/raw/archive/png/test
data/raw/archive/png/test_labels
```

During training and evaluation, images and masks are resized to 256x256 for the current TinyUNet baseline.

---

## Learning Goals

I built OrbitalVision to learn more about computer vision, PyTorch, and the full workflow behind building a working AI model on a specific dataset. My goal was not just to call a pretrained model, but to understand how to take raw image and mask data, prepare it for training, build a model around it, train it, evaluate it, and use it for prediction.

A major goal was to learn a new architecture: U-Net. Before this project, the U-Net architecture and the overall data flow felt intimidating. I wanted to understand how satellite images and building masks move through a segmentation pipeline, how the tensors are shaped, how the model outputs a mask, and how supporting scripts like training, prediction, evaluation, and visualization fit together.

I also wanted OrbitalVision to prove that I can build and finish an end-to-end AI project. I wanted the project to be useful, visually understandable, and explainable to people who are not software engineers.

---

## What I Learned

Through OrbitalVision, I learned how much work goes into building a complete computer vision pipeline. I learned how to create a custom PyTorch dataset for paired satellite images and building masks, verify tensor shapes, normalize images, resize data, and prepare inputs for a segmentation model.

One of my biggest learning moments was understanding how much useful information is stored during training. The training logs helped me track loss and metrics over time, while checkpoints allowed me to save the best model and reload it later for prediction. This helped me understand the connection between training, evaluation, checkpointing, and inference.

The data flow became one of the strongest parts of the project for me. I got repeated practice with the core inference pattern:

```python
logits = model(image_batch)
prob = torch.sigmoid(logits)
pred = prob > THRESHOLD
```

This helped me understand the difference between raw logits, probability maps, and final binary masks.

I also learned a lot about debugging machine learning models. I used shape prints, mask value checks, positive pixel ratios, overfit-batch testing, and metric outputs to make sure each stage of the pipeline worked before scaling up. The overfit-batch experiment was especially important because it proved the model and training loop could learn before I trained on the full dataset.

Before this project, I did not understand IoU or Dice score well. Now I understand why they are useful for segmentation. I also learned that precision and recall matter, but they need to be interpreted carefully in pixel-level tasks where the background class dominates most of the image.

Thresholding was another important lesson. Early on, the model predicted very little because the threshold was too strict, so I tested different thresholds and found that 0.3 worked better for the current model setup.

I also learned that visual inspection alone is not enough. Some prediction differences are very small at the pixel level, so metrics helped me understand model performance more clearly than just looking at masks.

---

## Model Overview

OrbitalVision uses a small U-Net-style architecture called `TinyUNet`.

The model contains:

* Encoder blocks for downsampling and feature extraction
* Max pooling for reducing spatial resolution
* A bottleneck layer for deeper feature representation
* Transposed convolutions for upsampling
* Skip connections to recover spatial detail
* A final `1x1` convolution that outputs binary segmentation logits

The model outputs raw logits with shape:

```text
[B, 1, H, W]
```

These logits are converted into probabilities using sigmoid, then thresholded into a binary predicted mask.

---

## Training Setup

Current training configuration:

| Setting              | Value                |
| -------------------- | -------------------- |
| Image size           | 256x256              |
| Batch size           | 2                    |
| Optimizer            | Adam                 |
| Learning rate        | 1e-3                 |
| Loss function        | BCEWithLogitsLoss    |
| Checkpoint selection | Best validation Dice |
| Prediction threshold | 0.3                  |

The best checkpoint is saved during training whenever validation Dice improves.

---

## Training History

### Loss Curve

![Training and validation loss](assets/figures/loss_curve.png)

### Validation Metrics

![Validation Dice and IoU](assets/figures/validation_metrics_curve.png)

### Precision and Recall

![Precision and recall](assets/figures/precision_recall_curve.png)

---

## Model Behavior and Limitations

The current model is able to predict the general shape and structure of many building regions. It performs especially well on neighborhoods or dense clusters of smaller buildings. However, it struggles more with large buildings, unusual roof shapes, and complex structures. In some cases, large buildings are predicted as separated clusters of smaller pixels instead of one connected footprint.

This suggests that future improvements could include training at a higher resolution, using a larger U-Net, adding Dice loss or BCE + Dice loss, and implementing full-resolution or sliding-window inference.

---

## Project Structure

```text
OrbitalVision/
  README.md
  requirements.txt
  .gitignore
  LICENSE

  data/
    README.md

  src/
    dataset.py
    model.py
    metrics.py
    train.py
    evaluate.py
    predict.py
    plot_history.py

  experiments/
    check_dataloader.py
    inspect_sample.py
    train_sanity.py
    overfit_batch.py

  assets/
    figures/
```

Main files:

* `src/dataset.py` — loads satellite images and binary building masks
* `src/model.py` — defines the TinyUNet model
* `src/metrics.py` — computes IoU, Dice, precision, and recall
* `src/train.py` — trains the model and saves the best checkpoint
* `src/evaluate.py` — evaluates the trained model on the test set
* `src/predict.py` — loads a checkpoint and saves prediction visualizations
* `src/plot_history.py` — plots training curves from saved history

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare dataset

Download the Massachusetts Buildings Dataset from Kaggle and place the PNG files in this structure:

```text
data/raw/archive/png/train
data/raw/archive/png/train_labels
data/raw/archive/png/val
data/raw/archive/png/val_labels
data/raw/archive/png/test
data/raw/archive/png/test_labels
```

### 3. Train model

```bash
python src/train.py
```

### 4. Evaluate model

```bash
python src/evaluate.py
```

### 5. Generate prediction visual

```bash
python src/predict.py
```

### 6. Plot training history

```bash
python src/plot_history.py
```

---

## Development Experiments

The `experiments/` folder contains sanity-check scripts used during development.

These include:

* Checking dataloader output shapes
* Inspecting image/mask pairs
* Testing one-batch training
* Intentionally overfitting a tiny batch

The overfit-batch experiment was used to verify that the model and training loop were capable of learning before moving to full training.

---

## Reflection

I am most proud of the data handling and metrics work in this project. Those were two of my biggest weaknesses going into OrbitalVision, and they became much stronger through building the full pipeline.

If I rebuilt the project, I would make more of the code reusable earlier, especially repeated plotting, checkpoint loading, and inference logic. However, building the scripts step by step helped me understand the workflow more deeply.

Overall, I want OrbitalVision to show that I can take a dataset, build a model around it for a specific purpose, train and evaluate it properly, and create visual outputs that make the model understandable. I also want it to show that I can learn quickly by building. I did not wait until I fully understood U-Net, IoU, Dice score, or every part of the segmentation workflow before starting. I built the project, learned each concept as it became necessary, and turned the result into a working end-to-end AI system.

---

## Current Limitations

* The model currently uses resized 256x256 images.
* Full-resolution/sliding-window inference is not implemented yet.
* The test split is small, so results should be interpreted as an early baseline.
* The model appears stronger on dense clusters of smaller buildings than on larger or unusually shaped buildings.
* Some small structures and edge cases are missed.
* The current loss function is BCEWithLogitsLoss only.

---

## Future Work

Potential improvements:

* Add Dice loss.
* Add BCE + Dice combined loss.
* Add `pos_weight` to `BCEWithLogitsLoss` for class imbalance.
* Train at 512x512.
* Increase model capacity.
* Add data augmentation:

  * Horizontal flips
  * Vertical flips
  * Random crops
  * Brightness/contrast changes
* Add GPU training support.
* Add early stopping.
* Add learning rate scheduling.
* Tune threshold on the validation set.
* Test full-resolution inference.
* Implement sliding-window prediction.
* Build a simple web demo.

---

## Status

OrbitalVision v1 is a working baseline segmentation pipeline:

* Dataset loading works.
* Model training works.
* Checkpoint saving works.
* Prediction visualization works.
* Test evaluation works.
* Final metrics are recorded.

Next major step: improve model quality and support larger/full-resolution imagery.
