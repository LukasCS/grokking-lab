# Resume lines: Grokking, measured

- Built a one-layer transformer in PyTorch from scratch and reproduced grokking on modular addition: 100% training
  accuracy by step 150, 100% on 6,586 never-seen pairs by step 8,250.
- Showed what the trained model computes: 3 of 48 Fourier frequencies hold 98.1% of the embedding energy, keeping
  only them leaves held-out accuracy at 100% while removing them drops it to chance, and a cosine formula over those
  3 frequencies explains 98.5% of the output-score variance; every ablation has a random-frequency control.
- Ran a 12-run weight decay x training-size ablation (2 seeds each): with half the data, the jump came at step
  600-700 with weight decay 1, 1,900-2,100 with 0.3, and not within 12,000 steps without weight decay.
- Found that pre-jump mistakes cluster at answer offsets the model's key frequencies cannot separate (mean cosine
  0.59 vs about 0 for evenly spread errors) and that swapped-pair training data gives an early accuracy edge
  (17.1% vs 0.2% at step 1,000).
- Made every reported number regenerate from saved runs, with a one-command check (9 checks) that re-measures the
  shipped model and fails if the README table drifts from the data.
