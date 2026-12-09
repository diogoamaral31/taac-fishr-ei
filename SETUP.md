# Installation and execution

The notebooks are distributed with their outputs, so **no installation is required to read the project**. This document describes how to execute the experiments.

| Objective | Procedure | Duration | Download |
|---|---|---|---|
| Read the report | open `notebooks/TAAC_FishrEI_final.ipynb` | – | none |
| Regenerate its tables and figures | Section 1, then *Run all* in that notebook | less than 1 min, CPU | none |
| **Execute the method** | Section 1, then `notebooks/TAAC_FishrEI_run.ipynb` or `RUN_ALL.bat` | **2 min, GPU** | **12 MB** |
| Repeat the complete study | Sections 1 and 4 | most of a day, GPU | several GB |

**Computational cost.** The complete study trains several hundred models on five datasets, with 10 seeds each. On an AMD RX 9070 XT graphics card it requires approximately 8 hours for Colored MNIST, Waterbirds and the additional experiments, and one night for the noise study. Execution on a CPU is not practical. The datasets, the extracted features and the models occupy approximately 20 GB. For this reason, the results are distributed with the code, together with a two-minute test that executes the complete method on one case.

## 1. Installation

Python 3.12 was used. The commands are executed in a terminal opened in this folder (on Windows, the *Anaconda Prompt*).

**a) Environment**

```
conda env create -f environment.yml
conda activate taac-fishr-ei
```

Without conda: `python -m venv .venv`, followed by `.venv\Scripts\activate`.

**b) PyTorch**, according to the graphics card

| Graphics card | Command |
|---|---|
| NVIDIA | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| None (two-minute test only, slower) | `pip install torch torchvision` |
| AMD | according to the ROCm documentation; PyTorch 2.9 with ROCm 7.2 was used |

**c) Remaining packages**

```
pip install -r requirements.txt
```

**d) Verification**

```
python run_all.py check
```

This command reports the versions of Python and PyTorch, the graphics card detected, any missing package and the steps already executed.

## 2. Two-minute test

The test is started in any of the following ways:

* *Run all* in `notebooks/TAAC_FishrEI_run.ipynb`;
* `python run_all.py quick`;
* `RUN_ALL.bat` (Windows). If double-clicking does not find the environment of Section 1, the file should be called from the Anaconda Prompt.

It downloads MNIST, trains the reference model, infers the five splits for one seed of Colored MNIST, trains Fishr on each split and displays the results next to the saved ones.

**The saved results are never overwritten.** The code is copied to a new folder, `taac_run`, located next to this one, where all data and results are stored. The variable `TAAC_WORK` sets a different location. The folder can be deleted after use.

## 3. Datasets

The downloads are automatic. Each step obtains the files it requires and stores them in `taac_run/data`. No account is needed.

| Dataset | Source | Approximate size | Step |
|---|---|---|---|
| MNIST (Colored MNIST) | torchvision | 12 MB | `quick`, `cmnist` |
| Waterbirds | WILDS | 1 GB | `waterbirds` |
| CelebA | WILDS | 1.3 GB | `noise_data` |
| CivilComments | WILDS | 90 MB | `noise_data` |
| PACS | Hugging Face | 200 MB | `noise_data` |
| ResNet-50 and DistilBERT (pretrained models) | torchvision, Hugging Face | 400 MB | `waterbirds`, `noise_data` |

A further dataset, VLCS, was considered but is not included, because its public link is not available.

## 4. Complete study

All experiments are executed with `python run_all.py all`, with `RUN_ALL.bat all` or from the last part of the execution notebook. A single step is executed by name, for example `python run_all.py cmnist`. An interrupted step can be restarted, and the longer ones resume from the point of interruption.

| Step | Content | Section of the report | Duration |
|---|---|---|---|
| `cmnist` | Colored MNIST: main results, explanations and diagnostic | 6 to 8 | 2 h 30 |
| `cmnist_lambda` | Colored MNIST: values of λ | 8.4 | 1 h 15 |
| `waterbirds` | Waterbirds: features, main results, controls and explanations | 6 and 7 | 1 h + download |
| `noise_data` | preparation of CelebA, CivilComments and PACS | 9 | 1 to 2 h + download |
| `noise_study` | noise study: four datasets, 15 settings | 9 | one night |
| `repair` | correction of the method | 9.4 | 1 h 45 |

At the end, the results are displayed next to the saved ones. Small differences are expected: on Colored MNIST, the Fishr penalty is multiplied by approximately 91,000, which amplifies the rounding differences between graphics cards. The results of the true environments and of the random split are the most stable.

## 5. Troubleshooting

| Message or problem | Solution |
|---|---|
| `GPU: none (slow)` on a computer with an NVIDIA card | PyTorch was installed without GPU support: `pip uninstall torch torchvision`, followed by step 1b |
| `No module named ...` | activate the environment (`conda activate taac-fishr-ei`) or repeat step 1c |
| `'noise_study' needs 'noise_data' first` | execute the step indicated, or `python run_all.py all` |
| `AttributeError` or `ImportError` in `wilds` | an incompatible version of pandas is installed: `pip install "pandas<3"` |
| Interrupted download | execute the same step again |
| The notebook uses a different Python | *Kernel > Change kernel*, or set `TAAC_PYTHON` to the path of the correct `python.exe` |
| Restart from the beginning | delete the folder `taac_run` |
