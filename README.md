# Privacy-preserving intrusion detection in IoT networks using differentially private federated learning and robustness to poisoning attacks

Code and results for the article above (PLOS ONE, manuscript PONE-D-26-52909, under revision).
The model is an attention-enhanced BiLSTM-CNN (AttBiLSTM-CNN), trained centrally, with FedAvg/FedProx,
with client-level DP-SGD (Opacus), and under label-flipping and update-boosting attacks,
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
| `checkpoints/` | training histories (`*_history.json`) and, in the archived release, the trained checkpoints (`*.pt`) |
| `revision_scripts/` | scripts added during the revision (see below) |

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

## Revision scripts
* `recompute_epsilon.py` (+ output): recomputes every privacy budget with Opacus 1.6.0.
* `tierA_inference.py`: re-evaluates every saved checkpoint in fp32: metrics, confusion matrices with
  counts, bootstrap confidence intervals, train/test duplicate check; writes the test-set predictions.
* `tierB/`: additional runs requested in review (extra seeds for FedAvg/FedProx, SMOTE ablation,
  server-side update-norm bounding, DP clipping-norm/learning-rate sensitivity); `TIER_B_RUNSHEET.md`.
  Their models are in `checkpoints/tierB/`, their metrics in `outputs/revision_tierB/`, and the fp32
  re-evaluation (metrics, confusion matrices, confidence intervals, predictions) in
  `outputs/revision_tierB/rescored/`.
* `duplicate_labels_check.py`: for every test row that also occurs in a training shard, checks whether
  the training set holds the same label, another label, or several labels for that feature vector.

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

## Licence
Code: MIT (see `LICENSE`). Results, metrics, predictions and checkpoints: CC BY 4.0.

## Citation
See `CITATION.cff`. Please cite the article and this archive.
