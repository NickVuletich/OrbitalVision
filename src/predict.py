"""
1. Load checkpoint
2. Load one image
3. Resize/preprocess image exactly like training
4. Run model
5. Convert logits → sigmoid probabilities
6. Threshold probabilities
7. Save:
   - probability heatmap
   - predicted binary mask
   - overlay image
   """