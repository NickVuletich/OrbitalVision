# OrbitalVision TODO Checklist

1. Clean project files

   * Remove unused imports.
   * Fix indentation/formatting.
   * Run a formatter like Black later.
   * Delete old debug prints that are no longer needed.
   * Keep useful shape/debug prints only where they help.

2. Clean GitHub repo

   * Make sure raw data is ignored.
   * Make sure checkpoints are ignored.
   * Make sure logs are ignored.
   * Make sure `__pycache__` is ignored.
   * Commit only source code, README, and small figures.

3. Make scripts more configurable

   * Add clear global variables at the top of each script.
   * Examples:

     * checkpoint path
     * image size
     * threshold
     * batch size
     * number of epochs
     * train/val/test paths
     * output paths
   * Avoid hardcoding paths deep inside the code.

4. Improve `train.py`

   * Keep checkpoint saving.
   * Keep training history saving.
   * Save best checkpoint by validation Dice.
   * Print best epoch at the end.
   * Add optional run name for output files.
   * Add optional checkpoint filename like:

     * `tiny_unet_best_100epochs.pt`
     * `tiny_unet_best_500epochs.pt`

5. Improve `predict.py`

   * Allow easy switching between train/val/test data.
   * Allow easy changing of sample index.
   * Save prediction figure automatically.
   * Save output with useful filenames.
   * Print checkpoint info.
   * Print prediction metrics.
   * Print prediction positive ratio and target positive ratio.

6. Create `evaluate.py`

   * Load best checkpoint.
   * Evaluate on the full test set.
   * Print average test IoU.
   * Print average test Dice.
   * Print average precision.
   * Print average recall.
   * Print average prediction positive ratio.
   * Print average target positive ratio.
   * No training in this file.

7. Save final prediction visuals

   * Save a strong prediction.
   * Save an average prediction.
   * Save a failure case.
   * Save test set examples, not only validation examples.
   * Use 4-panel figures:

     * input image
     * ground truth mask
     * probability heatmap
     * predicted mask

8. Plot training history

   * Use `train_history.json`.
   * Plot train loss.
   * Plot validation loss.
   * Plot validation Dice.
   * Plot validation IoU.
   * Save plots to `outputs/figures/`.

9. Test actual-size data handling

   * Current model uses 256x256 resized images.
   * Add support for full-size image prediction later.
   * Try simple resize-back method first.
   * Later add patch/sliding-window inference.
   * Make sure output mask can align with original image size.

10. Make code more modular

* Move repeated plotting code into a helper function.
* Move repeated checkpoint loading into a helper function.
* Move repeated inference code into a helper function.
* Possible future helper files:

  * `utils.py`
  * `visualize.py`
  * `inference.py`
  * `config.py`

11. Improve model quality

* Add Dice loss.
* Add BCE + Dice combined loss.
* Add `pos_weight` to `BCEWithLogitsLoss` for class imbalance.
* Train at 512x512.
* Increase model capacity.
* Try a deeper U-Net.
* Try more channels in the encoder/decoder.

12. Add data augmentation

* Horizontal flips.
* Vertical flips.
* Random crops.
* Brightness/contrast changes.
* Rotation if masks stay aligned correctly.
* Make sure image and mask receive the same spatial transforms.

13. Improve training workflow

* Add GPU support.
* Add early stopping.
* Add learning rate scheduling.
* Add random seeds for reproducibility.
* Add better checkpoint names.
* Add better logging.
* Add train/val/test config values at top.

14. Tune threshold

* Test thresholds like:

  * 0.1
  * 0.2
  * 0.3
  * 0.4
  * 0.5
* Pick best threshold using validation set.
* Evaluate final chosen threshold on test set.

15. Evaluate final model properly

* Use validation set for model/threshold decisions.
* Use test set only for final reporting.
* Report:

  * test IoU
  * test Dice
  * test precision
  * test recall

16. Improve README

* Explain project goal.
* Explain dataset setup.
* Explain model architecture.
* Explain how to train.
* Explain how to predict.
* Show example outputs.
* Show final metrics.
* List limitations.
* List future improvements.

17. Write short project report

* Problem statement.
* Dataset.
* Preprocessing.
* Model architecture.
* Training setup.
* Metrics.
* Results.
* Prediction examples.
* Failure cases.
* Future work.
* What I learned.

18. Possible web demo later

* Upload satellite image.
* Run trained model.
* Show heatmap.
* Show predicted mask.
* Show overlay.
* If ground truth is uploaded, show IoU/Dice metrics.
* Later add map-area selection.

19. Final OrbitalVision v1 definition of done

* `dataset.py` works.
* `model.py` works.
* `metrics.py` works.
* `train.py` works.
* `predict.py` works.
* `evaluate.py` works.
* Final test metrics are recorded.
* Prediction figures are saved.
* Training curves are saved.
* README is updated.
* Short report/writeup is done.
* GitHub repo is clean.
* Raw data/checkpoints are not pushed.
