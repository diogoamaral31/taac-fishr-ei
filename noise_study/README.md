# Label-noise study and correction of the method

The study tests whether the presence of incorrect labels explains the failure of Fishr-EI (Section 9 of the report). The protocol of Waterbirds is repeated on four datasets, with 0%, 5%, 10% or 25% of incorrect labels in the training set. The validation and test sets are not modified. The study is exploratory.

| Dataset | Task | Spurious feature | Metric |
|---|---|---|---|
| Waterbirds | landbird or waterbird | background | worst-group accuracy |
| CelebA | blond hair | gender | worst-group accuracy |
| CivilComments | toxicity | mention of an identity group | worst-group accuracy |
| PACS | seven object classes | visual style (domain) | accuracy on the held-out domain |

PACS was not executed with 5% of incorrect labels, to limit the computational cost. The code also supports VLCS, which was not available for download.

## Execution

The recommended procedure is `python run_all.py waterbirds noise_data noise_study`, followed by `python run_all.py cmnist cmnist_lambda repair` (see [`SETUP.md`](../SETUP.md)), which executes the following scripts in a separate folder.

| Script | Function |
|---|---|
| `prepare.py` | downloads the datasets and extracts the features |
| `orchestrate.py` | executes all settings, one process per setting; an interrupted execution can be resumed |
| `run_job.py` | executes one setting: reference model, five splits, training, selection on validation data and diagnostics |
| `trainer.py` | trains all combinations of λ and weight decay simultaneously on the GPU |
| `mechanism.py` | computes the correlation between the criterion and the error of the reference model |
| `summarize.py` | computes the tables and the tests of hypotheses H1 to H4 |
| `repair.py`, `analyze_extra.py` | correction of the method (Section 9.4 of the report) and its analysis |

## Hypotheses

| Hypothesis | Statement | File in `results/noise_study/` |
|---|---|---|
| H1 | Fishr-EI is significantly better than EIIL and the ERM-error split (success criterion) | `H1_rule.csv` |
| H2 | the incorrect labels are concentrated in the small group | `H2_mechanism.csv` |
| H3 | the difference in noise between the groups predicts the advantage over the random split | `H3_points.csv` |
| H4 | incorrect labels remove the advantage over the random split | `H4_noise_effect.csv` |
