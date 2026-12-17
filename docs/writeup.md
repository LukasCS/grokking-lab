## The setup

The task is (a + b) mod 97. There are 97 x 97 = 9,409 possible pairs. A random {n_train} of them (30%) are used for training and the other {n_test} are held out. The model is a one-layer transformer with 4 attention heads, width 128 and an MLP of 512 neurons, trained with full-batch AdamW (learning rate 0.001, weight decay 1.0). The input is three tokens: a, b and "=". The model answers at the "=" position.

## 1. The jump

The model gets 99% of the training pairs right by step {memorize_step}. On the held-out pairs it stays near chance for thousands of steps, and its held-out loss climbs far above the loss of random guessing (4.57). Then held-out accuracy goes from 21% at step 6,000 to 97% at step 8,000, and reaches 99% at step {grok_step}. Nothing in the training data or the learning rate changes at that point.

![](figures/1-main-run.png)

A plain two-layer MLP on one-hot inputs, trained on the same split with the same optimizer, also memorizes at once and also generalizes later, at step {mlp_grok} (one seed each). So the delayed jump is not special to attention.

The same transformer setup on (a - b) mod 97 did not generalize within 20,000 steps: held-out accuracy ended at {sub_acc}. Why subtraction is slower here was not tested; one candidate is that subtraction has no swapped-pair shortcut (see section 5).

![](figures/2-baseline.png)

## 2. When does it happen?

{grid_text}

Reading the grid: more weight decay and more training data both make the jump come sooner, and with no weight decay it did not come at all in this budget. With half of the pairs and no weight decay, held-out accuracy reached about 51-55% by step 2,000 and then stayed flat to step 12,000 while the weight norm kept growing; with weight decay 0.3 on 30% of the pairs it was still creeping up (3.8% at step 2,000, 7.8% at step 12,000 for seed 0), so a longer run might still jump. Weight decay 1 with 30% of the pairs (the main run's setting) jumped at step 8,300 for both seeds, matching the main run (8,250, logged every 50 steps instead of 100). This agrees with the explanation that weight decay slowly removes the memorized solution, but two seeds per cell is a small sample.

![](figures/3-ablation-grid.png)

## 3. What the model computes

Each of the 128 embedding columns is a function of the input number a, so it can be split exactly into a constant plus 48 frequency parts (cos and sin of 2πka/97). In the trained model, {energy} of the embedding energy sits in just {n_keys} frequencies: k = {keys}.

![](figures/4-fourier.png)

Three tests check that these frequencies are what the model actually uses, each with a random control:

- Keep only the key frequencies in the embedding: held-out accuracy stays at {keep_acc}. Keeping the same number of random other frequencies drops it to chance.
- Remove the key frequencies: held-out accuracy falls to {remove_acc} (chance is 1.0%). Removing the same number of random frequencies changes nothing.
- The model's output scores for all 9,409 pairs and 97 possible answers are fitted by the formula Σ α_k cos(2πk(a + b − c)/97) over the key frequencies alone with R² = {r2}. The same formula with random frequencies explains almost nothing.

The formula is the point. cos(2πk(a + b − c)/97) is largest exactly when c = (a + b) mod 97, so a model whose scores follow this formula computes the sum with sine and cosine waves of the inputs. This is the algorithm Nanda et al. (2023) describe, measured here again with random-frequency controls. Every one of the 512 MLP neurons has its strongest frequency among the key frequencies, and most neurons respond almost entirely to a single one (table below).

## 4. Progress you cannot see in the accuracy

The same tests, run on checkpoints every 250 steps with the final model's key frequencies, show the structure forming long before held-out accuracy moves. From step 1,000 to step 7,000 the share of embedding energy in the key frequencies rises steadily (13% to 39%), and the training loss with those frequencies removed keeps climbing (2.39 to 9.27): the model depends on them more and more, even for pairs it has memorized. Before the jump, the held-out loss with only the key frequencies kept is lower than the full model's, so the other parts of the embedding are what hurt held-out answers. This matches the explanation in Nanda et al. (2023) that weight decay slowly removes the memorized solution; the measurements here agree with it but do not prove that weight decay is the cause.

![](figures/5-progress.png)

## 5. What the mistakes look like

Before the jump, a held-out pair is far more likely to be right if its swapped twin (b, a) was in the training set: at step 1,000 it is 17.1% against 0.2%. This suggests the model picks up that a + b = b + a well before it learns addition (an inference from the accuracy split, not a separate test).

![](figures/6-mirror.png)

When the model is about half right (step {mid_step}), its wrong answers are not spread evenly. They pile up at a few fixed distances d from the true answer (d = 9, 19, 78 and 88, that is ±9 and ±19). In the final model's formula, answer c + d gets the score Σ α_k cos(2πkd/97), which is close to the top score when that cosine is close to 1 for the key frequencies. Averaged over all wrong answers at that checkpoint, the cosine is {offset_sig} (it would be 0 if wrong answers were spread evenly). So the mistakes are answers the key frequencies cannot yet tell apart from the right one.

![](figures/7-error-offsets.png)

## All measured numbers

{results_table}

## Limits

This reproduces and extends published work (Power et al. 2022; Nanda et al. 2023); it is not a new discovery. One prime, one model size, 2 seeds per grid cell and a 12,000-step cap, because it ran on a CPU. The larger sweep is scripted for a GPU and listed as not run yet in the README.
