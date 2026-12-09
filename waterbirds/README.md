# Waterbirds

Fishr is trained on five splits of the training set (`true`, `random`, `erm_errors`, `eiil`, `fishr_ei`), with 10 seeds, and compared with ERM. The model is a logistic regression on fixed features of a ResNet-50 pretrained on ImageNet (2,048 dimensions). Sections 6 and 7 of the report present the results.

## Execution

The recommended procedure is `python run_all.py waterbirds` (see [`SETUP.md`](../SETUP.md)), which executes the following scripts in a separate folder.

| Script | Function |
|---|---|
| `download_data.py` | downloads the dataset |
| `extract_features.py` | extracts the features of the ResNet-50 |
| `reference.py` | trains the reference ERM models and stores their gradients |
| `run_grid.py` | trains Fishr on the five splits and selects the hyperparameters on validation data |
| `control_lambda0.py` | repeats the training without the penalty (Section 6.4 of the report) |
| `xai_surrogate.py` | computes the surrogate decision trees |

`common.py` and `eiil.py` contain the shared functions. `train_last_layer.py` contains the training procedure and a preliminary exploration.

## Protocol

**Groups.** The four groups combine the bird and the background. The groups in bold are bias-conflicting.

| Group | Bird | Background | Training examples |
|---|---|---|---|
| g0 | landbird | land | 3,498 |
| **g1** | landbird | water | 184 |
| **g2** | waterbird | land | 56 |
| g3 | waterbird | water | 1,057 |

**True environments.** The dataset has no official environments. For each seed, the examples of the majority groups (g0 and g3) are divided equally between two environments, and those of the minority groups (g1 and g2) in the proportion 10% / 90%. The shortcut is thus stronger in the first environment (approximately 99% of agreement) than in the second (approximately 90%).

**Random split.** The training set is shuffled and divided into two halves, without using the groups.

**Selection of hyperparameters.** For each split, λ ∈ {10², 10³, 10⁴, 10⁵, 10⁶} and the weight decay ∈ {10⁻³, 10⁻², 10⁻¹} are selected by the worst-group accuracy on the official validation set, averaged over the 10 seeds. For EIIL, the number of steps and the learning rate of the inference are selected simultaneously. The inference of Fishr-EI has no hyperparameters. The test set is used only to report the results.

**Metrics.**

* `worst_group_acc`: lowest accuracy over the four groups of the test set.
* `test_acc`: average of the group accuracies, weighted by the proportions of the groups in the *training* set, as is customary for this dataset. The unweighted average is available in `grid_val.csv`.
* `partition_purity`: proportion of examples assigned to the correct group (bias-aligned or bias-conflicting). Placing all examples in one group yields 0.95.

**Output files.** `grid_val.csv` contains the complete grid, `selected_hparams.json` the selected hyperparameters and `diagnostics.csv` the size and purity of the groups.
