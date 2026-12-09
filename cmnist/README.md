# Colored MNIST

Fishr is trained on five splits of the training set (`true`, `random`, `erm_errors`, `eiil`, `fishr_ei`), with three levels of label noise (0.05, 0.10 and 0.25) and 10 seeds. Sections 6 to 8 of the report present the results.

## Execution

The recommended procedure is `python run_all.py cmnist`, followed by `python run_all.py cmnist_lambda` (see [`SETUP.md`](../SETUP.md)), which executes the following scripts in a separate folder.

| Script | Function |
|---|---|
| `reference.py` | trains the reference ERM models and stores their gradients |
| `select_inference.py` | selects the inference parameters of EIIL on validation data |
| `run_grid.py` | trains Fishr on the five splits (5 × 3 × 10 models) |
| `xai.py` | computes the colour counterfactual and the surrogate trees |
| `diag_sweep.py` | computes the composition of the groups (Section 8.1 of the report) |
| `mechanism.py` | computes the data of Section 8.2 of the report |
| `lambda_sweep.py` | repeats the training with other values of λ (Section 8.4 of the report) |

`common.py`, `splits.py` and `grid_io.py` contain the shared functions. `random_envs.py` executes the official implementation of Fishr with random environments (Checkpoint 2), whose results are in `results/cmnist/fishr_reproduction.md` and `results/cmnist/checkpoint2_sweep.csv`.

## Protocol

* **Data.** Identical to the official implementation of Fishr: two training environments with colour noise of 0.2 and 0.1, a test environment with 0.9, and 14 × 14 images with two channels. For a given noise level and seed, all splits use exactly the same examples, so the comparisons are paired.
* **Validation.** 10% of each training environment. It is not used for training.
* **Fishr.** Hyperparameters of the original paper: 390 hidden units, learning rate 4.9·10⁻⁴, weight decay 1.1·10⁻³, λ = 91,257, penalty activated at step 190, 501 steps. The per-example gradients of the last layer are computed in closed form and agree with BackPACK to within 3·10⁻⁸.
* **Reference model.** ERM with the same architecture and number of steps.
* **EIIL.** Re-implementation of the official code (`splits.py`).
* **Purity.** The column `partition_purity` of `results/raw/cmnist.csv` is measured against the true environments, which differ only in the colour noise and are almost indistinguishable example by example. The purity used in the report (`purity_color_group` in `results/cmnist/split_stats.csv`) is measured against the groups defined by the agreement between colour and label.

## Selection of the inference parameters

Fishr-EI has no inference parameters. For EIIL, the number of steps and the learning rate are selected with three seeds (100, 101 and 102) that are not used in the main experiments. Neither the test set nor the true environments are consulted.

1. For each candidate, the split is inferred, Fishr is trained on it, and the accuracy is measured on each group of the validation set.
2. The criterion is the lowest of these accuracies, over the groups of all candidates and the groups of correct and incorrect predictions of the reference model. Groups with less than 5% of the validation set are excluded.
3. Candidates whose smaller group contains less than 5% of the training set are not eligible.
4. For each noise level, the candidate with the best mean over the three seeds is selected.
