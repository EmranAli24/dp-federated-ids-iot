# Tier B run-sheet: APPROVED 13 Dec 2026, ready to run (notebooks built and smoke-tested)

**Ready-to-run files (in `revision_scripts/tierB/`)** — built from the original notebooks by `build_tierB_notebooks.py` (exact, asserted edits); smoke-tested on fake data on 13 Dec 2026 (all pass; B4 resume keeps every accountant step, ε matches an independent recomputation):
| Order | File | Runtime | Runs |
|---|---|---|---|
| 0 | `B2_prepare_data.py` (`!python …/tierB/B2_prepare_data.py`) | CPU | data for B2; stops if the split differs from `val_test.npz` |
| 1 | `B2_smote_ablation.ipynb` | L4/A100 (bf16) or T4 | 6 |
| 2 | `B1_fedavg_fedprox_seeds.ipynb` | **L4** (bf16 native, as the A100 in E2; on T4 it runs fp32) | 4 |
| 3 | `B4_dp_sensitivity.ipynb` | T4 or L4 | 5 |
| 4 | `B3_update_norm_bounding.ipynb` | T4 or L4 | 2 |

All write only to `checkpoints/tierB/` and `outputs/revision_tierB/` (originals cannot be overwritten). Re-running a notebook skips finished runs and resumes an unfinished one.
**Design notes found while building:** NB03 enables bf16 whenever `is_bf16_supported()`, which on a T4 is *emulated* (~40x slower, NB06 comment), so B1 uses NB06's native-only rule. B3 uses a per-round bound M_t calibrated on the clean control (the attacker holds 1 of the 2 slots every round, so the attacked round's median would be useless). B4: with Adam, the clipping norm C mostly cancels out (all gradients clipped -> update scale-invariant), so small C effects are expected; the lr runs are the informative ones.

---
Plain-language summary: Tier B means 4 small groups of new training runs. Each one answers a reviewer request with evidence instead of words. Each group uses an existing notebook with a few lines changed. Nothing here has been run.

## Rules for every run
1. Work only in `My Drive/IDS_Research_revision` (the copy), never in `IDS_Research`.
2. **New file names.** Every run gets its own tag, so no original checkpoint is overwritten. Before you start, check that `resume_path`/`final_path` contain the new tag.
3. **Time 1 round (or 1 epoch) first.** The notebooks print a `[COST]` line. Stop if it is far from the estimate below.
4. Runtime: T4 or L4. An A100 gains little, because DPLSTM is unrolled in Python.
5. After each run, copy `*_metrics.json` and `*_history.json` into `outputs/revision_tierB/`.

| Group | What it answers | Notebook | Runs | T4-h (CLAUDE.md estimate) |
|---|---|---|---|---|
| B1 | R1 / editor: single seed for FedAvg vs FedProx | NB03 | 4 | 17-34 |
| B2 | R2 #5: "SMOTE is too aggressive" | NB01 (one save) + NB06-style central training | 6 | 3-8 |
| B3 | Editor: the server-side defence we only *suggest* | NB05 | 2 | 14 |
| B4 | Editor / R1: DP clip-norm and learning-rate sensitivity | NB04 | 5 | 22 |

---

## B1: FedAvg / FedProx with seeds 43 and 44 (BoT-IoT, 60 rounds x 5 epochs, B = 256)
- NB03 seeds everything from `CONFIG['RANDOM_SEED']` (L54-62), including the round-wise client choice (`np.random.choice`, L308). So changing the seed changes the initial weights, the client order and the shuffling.
- Edits in the setup cell:
  ```python
  CONFIG['RANDOM_SEED'] = 43          # then 44
  RUN_SUFFIX = f"_s{CONFIG['RANDOM_SEED']}"
  ```
  In `run_federated` (L276-277):
  ```python
  resume_path = f'{CKPT}/federated_{ds_name}_{aggregation}{RUN_SUFFIX}_checkpoint.pt'
  final_path  = f'{CKPT}/federated_{ds_name}_{aggregation}{RUN_SUFFIX}_model.pt'
  ```
  Use the same suffix for the metrics/history JSON names.
- The data split stays the seed-42 split (processed/ is reused). Only the training randomness changes. Say so in the paper.
- Runs: fedavg_s43, fedprox_s43, fedavg_s44, fedprox_s44 (BoT-IoT only).
- Report: mean ± SD over seeds 42-44 for macro-F1, with the fp32 evaluation from `tierA_inference.py --tierB` (finds every Tier B model in `checkpoints/tierB/` automatically; results in `outputs/revision_tierB/rescored/`).

## B2: SMOTE ablation (centralised, BoT-IoT, seeds 42-44)
Arms: (a) **no SMOTE, class-weighted loss**; (b) **reduced SMOTE**.
1. **NB01, one change.** Just before `balance_train(...)` (L456), save the scaled, un-balanced training partition:
   ```python
   np.savez(f'{out}/train_unbalanced.npz', X=X_tr.astype(np.float32), y=y_tr.astype(np.int64))
   ```
   Re-run NB01 only up to that cell, so the existing client shards are not touched. Check that the split matches: train size 2,934,817 (code_audit.md §5).
2. **Training:** copy NB06's central loop: 40 epochs, patience 8, selection by validation macro-F1, same model. Load `train_unbalanced.npz` instead of the shards.
   - Arm (a): no resampling, and
     ```python
     counts = np.bincount(y_tr, minlength=C); w = counts.sum() / (C * counts)
     criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
     ```
   - Arm (b): `SMOTE(sampling_strategy={c: target_c}, k_neighbors=5, random_state=seed)`, with `target_c = min(10 * n_real_c, n_majority_after_undersampling)`. **Assumption — choose the factor with the professor** (10x keeps Theft at about 630 instead of 1,320,208).
3. Tags: `smoteabl_botiot_{a|b}_s{seed}`. Evaluate on the **same** test set. Report macro-F1 and Normal/Theft precision/recall next to the existing centralised result.

## B3: Server-side update-norm bounding against the 20% update boost (BoT-IoT, DP off)
- The paper currently only *suggests* this defence (Sun et al. 2019). This group tests it.
- In NB05, wrap the aggregation (`fedavg_aggregate`, L363):
  ```python
  def bound_updates(global_sd, client_sds, M):
      out = []
      for sd in client_sds:
          delta = {k: sd[k].float() - global_sd[k].float() for k in sd if sd[k].is_floating_point()}
          norm = torch.sqrt(sum((d ** 2).sum() for d in delta.values())).item()
          s = min(1.0, M / (norm + 1e-12))
          out.append({k: (global_sd[k].float() + s * delta[k]).to(sd[k].dtype) if k in delta else sd[k]
                      for k in sd})
      return out
  # before aggregation, each round:
  client_sds = bound_updates(global_sd, client_sds, M=BOUND_M)
  ```
  `BOUND_M` = the median honest update norm. Read it from the clean DP-off run, or compute it on the fly as the median norm over the clients of the current round (state which one in the paper).
- Runs: `rob_botiot_dpoff_grad_scale_1_bounded` and `rob_botiot_dpoff_none_0_bounded` (the clean control under the same defence). 30 rounds x 5 epochs, as in E7 (T = 61,950 = 30 x 5 x 413).
- Report: accuracy/macro-F1 against the existing unbounded runs (accuracy 40.48 / macro-F1 16.54 with one attacker).

## B4: DP clip-norm and learning-rate sensitivity (BoT-IoT, flat clipping, eps* = 2)
- Shorter schedule: **R = 10, E = 2**, B = 512, n_min = 211,090 → 413 steps per epoch, **T = 8,260**.
- **Recalibrated σ = 0.8398** (Opacus 1.6.0 RDP, δ = 1e-5; gives ε = 1.996). Computed on 12 Dec 2026. Re-check it in Colab with `get_noise_multiplier` before the run.
- 5 runs: (C = 1.0, lr = 1e-3) baseline at the short schedule; C = 0.5 and C = 2.0 at lr = 1e-3; lr = 5e-4 and lr = 2e-3 at C = 1.0.
- **Accounting fix:** give each client its own `RDPAccountant` (as NB05 does), not NB04's shared `global_accountant` (code_audit.md §2c). Do not reset `accountant_steps_log` on resume (§2d). Report ε as the per-client worst case, and as ≤ ε*.
- Tags: `dpsens_botiot_C{c}_lr{lr}`.

## Not in Tier B (waiting for the supervisor): C-lite / C-full
20% label flip ± DP, NB05/NB05b with `ATTACK_TYPES=['label_flip']` and new tags: C-lite is 15×2 with seeds 42-44; C-full is 30×5 with seeds 43-44. **Do not run** until the supervisor chooses.
