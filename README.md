# Privacy-preserving intrusion detection in IoT networks using differentially private federated learning and robustness to poisoning attacks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25566669.svg)](https://doi.org/10.5281/zenodo.25566669)

Code and results for the article above (PLOS ONE, manuscript PONE-D-26-52909, under revision).
Archived on Zenodo: https://doi.org/10.5281/zenodo.25566669
The model is an attention-enhanced BiLSTM-CNN (AttBiLSTM-CNN) for multi-class intrusion detection.
It is trained centrally, with FedAvg and FedProx over five non-IID clients, with record-level DP-SGD
inside each client (Opacus, RDP accounting), and under label-flipping and update-boosting attacks,
on BoT-IoT and N-BaIoT.

## Datasets (not redistributed)
* **BoT-IoT** (10-best-features 5% subset), UNSW Canberra: https://research.unsw.edu.au/projects/bot-iot-dataset
* **N-BaIoT**, UCI Machine Learning Repository: https://doi.org/10.24432/C5RC8J

Place the raw CSV files in `raw/bot_iot/` and `raw/nbaiot/` under the project root and run
`notebooks/01_preprocessing.ipynb`; it writes the client shards, the validation/test split and the
scaler to `processed/` (seed 42). `processed/*/meta.json` here lets you check that your split matches ours.

## Layout
| Path | Content |
|---|---|
| `config.json` | every hyperparameter (seed 42); `ROOT` is the project folder on Google Drive |
| `lib/fl_ids_lib.py` | the shared model definition |
| `notebooks/` | the experiment notebooks, run in order on Google Colab |
| `outputs/` | per-run metrics (`*_metrics.json`) and summary tables (`*.csv`, `final_tables.md`) |
| `checkpoints/` | the trained models behind the reported metrics (`*.pt`) and training histories (`*_history.json`) |
| `revision_scripts/` | scripts of the evaluation and experiments added during the revision (see below) |

## Notebook -> experiment (Table "Experimental design" in the article)
| Notebook | Experiment |
|---|---|
| `00_setup_and_config` | folder layout and `config.json` |
| `01_preprocessing`, `eda_preprocessing` | cleaning, split, scaling, SMOTE, Dirichlet partition (alpha = 0.5, 5 clients); EDA |
| `02_model_and_central` | E1 centralised upper bound |
| `03_federated_learning` | E2 FedAvg and FedProx |
| `04_dp_and_adaptive_clipping` | E3 DP sweep, E4 adaptive clipping |
| `06_experiment_runner` | E5 architecture ablation (seeds 42-44), E6 attention weights |
| `05_robustness`, `05b_robustness_nbaiot` | E7 and E8 poisoning robustness |
| `07_evaluation_and_figures` | tables and figures |

## Revision: evaluation and experiments E9-E13
All scripts take `--root <project_dir>`, the folder that holds `config.json`, `lib/`, `processed/`
and `checkpoints/`. Folder names follow the order in which the work was done: `tierA` is the
re-evaluation, `tierB` holds E9-E12 and `tierC` holds E13.

| Experiment | Code | Models | Results |
|---|---|---|---|
| fp32 re-evaluation of the 47 original runs (E1-E8) | `tierA_inference.py`, `duplicate_labels_check.py` | `checkpoints/` | `outputs/revision_tierA/` |
| Privacy budgets | `recompute_epsilon.py` | - | `recompute_epsilon_output.txt` |
| E9 FedAvg and FedProx, seeds 43 and 44 (4 runs) | `tierB/B1_fedavg_fedprox_seeds.ipynb` | `checkpoints/tierB/` | `outputs/revision_tierB/` |
| E10 oversampling ablation, seeds 42-44 (6 runs) | `tierB/B2_prepare_data.py`, `tierB/B2_smote_ablation.ipynb` | `checkpoints/tierB/` | `outputs/revision_tierB/` |
| E11 server-side update-norm bounding (2 runs) | `tierB/B3_update_norm_bounding.ipynb` | `checkpoints/tierB/` | `outputs/revision_tierB/` |
| E12 DP clipping-norm and learning-rate sensitivity (5 runs) | `tierB/B4_dp_sensitivity.ipynb` | `checkpoints/tierB/` | `outputs/revision_tierB/` |
| E13 label flipping with and without DP, seeds 42-44 (12 runs) | `tierC/tierC_run.py` | `checkpoints/tierC/` | `outputs/revision_tierC/` |

**Re-evaluation.** `tierA_inference.py` loads every checkpoint in fp32 (no autocast, TF32 off) and
writes the metrics, confusion matrices with counts, 95% bootstrap confidence intervals, the test-set
predictions (`preds/`) and the exact train/test duplicate count with de-duplicated scores
(`duplicates.json`). `duplicate_labels_check.py` checks the labels of the duplicated rows
(`duplicates_labels.json`).

    python revision_scripts/tierA_inference.py --root <project_dir>            # E1-E8
    python revision_scripts/tierA_inference.py --root <project_dir> --tierB    # E9-E12 -> outputs/revision_tierB/rescored/
    python revision_scripts/duplicate_labels_check.py --root <project_dir>
    python revision_scripts/recompute_epsilon.py <site_dir>   # <site_dir>: a folder with Opacus 1.6.0 (pip install --target)

**E9-E12.** Each notebook is derived from the original notebook of the comparable experiment by
`tierB/build_tierB_notebooks.py`, through exact, asserted text replacements, so the training code is
the original code. The notebooks write only to `checkpoints/tierB/` and `outputs/revision_tierB/`.
Run `tierB/B2_prepare_data.py` before the E10 notebook; it writes the two additional training sets to
`processed/botiot/tierB/`. The fp32 re-evaluation of these models is in `outputs/revision_tierB/rescored/`.

**E13.** The clean control and 20% label flipping (attacker = client 0), each with and without DP
(epsilon* = 2, delta = 1e-5, noise multiplier 0.8936, 12,390 DP steps), repeated over seeds 42, 43 and
44 with a reduced budget of 15 rounds x 2 local epochs. Within a seed the four runs start from the same
initial weights. `tierC_run.py` is generated from `notebooks/05_robustness.ipynb` by
`build/build_tierC.py`; it saves a checkpoint after every client and resumes from it after an
interruption, and `build/test_killresume.py` checks that an interrupted and resumed run gives the same
predictions, epsilon and number of DP steps as an uninterrupted one. `expected_md5.json` lists the
checksums of the input files (`--check-files`).

    python revision_scripts/tierC/tierC_run.py --root <project_dir> --check-files
    python revision_scripts/tierC/tierC_run.py --root <project_dir> --variant lite --seed 42

The E13 runs were trained and scored in fp32 (TF32 off) on an NVIDIA GeForce RTX 3060 with
Python 3.12.10, PyTorch 2.14.1+cu130 and Opacus 1.6.0 (`outputs/revision_tierC/versions_lite_s*.json`).
Metrics with bootstrap confidence intervals and confusion matrices are in
`outputs/revision_tierC/*_metrics.json`, test-set predictions in `*_preds.npz` and the run logs in
`outputs/revision_tierC/logs/`. The logs record interruptions of the training computer (a planned
power-cut test, restarts, shutdowns and crashes); every interrupted run resumed from its last
checkpoint (`[RESUME]` lines, with its privacy accountant state), and none was started over.

## Important note on the DP-sweep epsilon values
In `outputs/dp_*_metrics.json` (E3, E4) the field `actual_epsilon` was logged with one privacy
accountant shared by all clients, and steps were lost when a run resumed. These logged values are
**not valid**. The noise of each run was calibrated correctly for its target, so the guarantee is
epsilon <= target (0.5, 1, 2, 5, 10; delta = 1e-5), which is what the article reports.
The robustness runs (E7, E8, `rob_*`) use one accountant per client and are correct
(see `revision_scripts/recompute_epsilon_output.txt`).

## Numbers in the article
All reported metrics come from a full-precision (fp32) evaluation of the selected checkpoints
(`outputs/backfill_*` and `revision_scripts/tierA_inference.py`). Some training-time metric files were
computed under bfloat16 and can differ slightly.

## Code as run
The notebooks, `lib/`, `config.json` and `revision_scripts/tierC/` (with `build/`) are the files that
produced the results, unchanged. In the other revision scripts and in the E9-E12 notebooks, comments
and printed messages were edited for this release; the computation is unchanged. An abstract-syntax-tree
comparison (docstrings removed, message strings masked) shows that every script and every notebook
code cell is identical to the version that was run. The operational files of the runs (run sheets and
the job scripts of the training computer) are not included.

## Licence
Code: MIT (see `LICENSE`). Results, metrics, predictions and checkpoints: CC BY 4.0.

## Citation
Please cite the article and this archive: https://doi.org/10.5281/zenodo.25566669 (the DOI always resolves to the
latest version). The author list and metadata are in `CITATION.cff`.
