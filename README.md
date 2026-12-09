# Fishr without environment labels: the Fishr-EI method

Final project of Advanced Topics in Machine Learning (M.IA009), 2026/27.
Afonso Coelho, Miguel Carvalho and Diogo Amaral.

## Summary

Fishr (Ramé et al., ICML 2022) is a method for out-of-distribution generalisation that requires every training example to be annotated with its environment. This project proposes **Fishr-EI**, which infers the environments from the per-example gradients of a reference model, and studies the conditions under which this inference is effective.

| Dataset | Fishr-EI | EIIL | ERM-error split | Success criterion |
|---|---|---|---|---|
| Waterbirds (worst-group accuracy) | **73.1%** | 67.9% | 66.6% | satisfied |
| Colored MNIST, label noise 0.25 (OOD accuracy) | 52.0% | 61.6% | 57.3% | not satisfied |

The success criterion, announced in advance, requires a statistically significant improvement over both label-free competitors. The analysis shows that the inferred groups reflect the errors of the reference model. The method is therefore effective when these errors originate in the spurious feature, and harmful when they originate in incorrect labels or in difficult examples.

## Contents of the delivery

| Component | Location |
|---|---|
| **Report** | [`notebooks/TAAC_FishrEI_final.ipynb`](notebooks/TAAC_FishrEI_final.ipynb) |
| Statistical tests | [`notebooks/TAAC_FishrEI_tests.ipynb`](notebooks/TAAC_FishrEI_tests.ipynb) |
| Execution of the experiments | [`notebooks/TAAC_FishrEI_run.ipynb`](notebooks/TAAC_FishrEI_run.ipynb) or `RUN_ALL.bat` |
| Presentation | [`slides/TAAC_FishrEI_slides.pdf`](slides/TAAC_FishrEI_slides.pdf) |
| Installation and downloads | [`SETUP.md`](SETUP.md) |

The notebooks are distributed with their outputs and can be read without installing any software.

## Execution

The report loads the saved results and executes in less than one minute, without a GPU. The experiments are executed as follows, after the installation described in [`SETUP.md`](SETUP.md).

| Command | Function | Duration |
|---|---|---|
| `python run_all.py check` | verifies the installation | seconds |
| `python run_all.py quick` | executes the method on Colored MNIST, for one seed | 2 minutes on a GPU |
| `python run_all.py all` | executes all experiments | most of a day on a GPU, 20 GB of disk space |
| `python -m pytest tests` | executes the unit tests | less than a minute |

The experiments are executed in a separate folder. The saved results are never overwritten.

## Organisation of the repository

```
notebooks/     report, statistical tests and execution notebook
slides/        presentation
shared/        Fishr-EI criterion, statistical analysis and result format
cmnist/        experiments on Colored MNIST
waterbirds/    experiments on Waterbirds
noise_study/   label-noise study on four datasets, and correction of the method
theory/        derivations, literature search, protocol and synthetic example
tests/         unit tests
results/       saved results
```

## Conventions

**Results.** The main results are stored in `results/raw/`, one file per dataset, with the columns `dataset, method, setting, seed, train_acc, test_acc, worst_group_acc, partition_purity`. The column `setting` contains the label noise for Colored MNIST and `default` for Waterbirds.

**Names of the methods.** `true` (true environments), `random` (random split), `erm_errors` (ERM-error split), `eiil`, `fishr_ei`, `erm` (ERM) and `erm_control` (ERM stopped at step 300).

**Statistical analysis.** Means and 95% confidence intervals over 10 seeds; paired two-sided Wilcoxon signed-rank test; Holm correction in two families, primary and secondary (`shared/stats.py`).

**Selection of hyperparameters.** Performed exclusively on validation data. The inference of Fishr-EI has no hyperparameters.

## Original code of Fishr

The reproduction of the published results (Section 3 of the report) uses the official implementations of Fishr and EIIL, which are not included, and the environment defined in `environment-fishr.yml`:

```
git clone https://github.com/alexrame/fishr external/fishr
git clone https://github.com/ecreager/eiil external/eiil
```
