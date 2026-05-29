"""
1. Set config values
   image_size
   batch_size
   learning_rate
   num_epochs
   threshold

2. Load train dataset
   data/raw/archive/png/train
   data/raw/archive/png/train_labels

3. Load validation dataset
   data/raw/archive/png/val
   data/raw/archive/png/val_labels

4. Create DataLoaders

5. Create TinyUNet

6. Create loss function and optimizer

7. For each epoch:
   - train over all training batches
   - compute average train loss
   - evaluate on validation batches
   - compute val loss, IoU, Dice, precision, recall
   - save best checkpoint

8. Save loss/metric history

training loop:
model.train()
loss.backward()
optimizer.step()

validation loop:
model.eval()
torch.no_grad()
no optimizer step

"""