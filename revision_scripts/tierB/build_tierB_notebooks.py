"""Build the Tier B notebooks from the ORIGINAL project notebooks (PONE-D-26-52909).

Each Tier B notebook is a copy of the original notebook that produced the
comparable result, with the smallest possible edits. Every edit is an exact,
asserted text replacement, so a mismatch with the original code stops the build.

Shared safety edits (all four notebooks):
  * ROOT -> My Drive/IDS_Research_revision (the copy, never the original);
  * CKPT -> checkpoints/tierB, OUT -> outputs/revision_tierB: new folders, so no
    original checkpoint, metric file or figure can be overwritten;
  * outputs cleared; plotting cells dropped (Tier A re-scores every model).

Usage:  python -I build_tierB_notebooks.py <notebooks_dir> <out_dir>
"""
import copy, json, re, sys
from pathlib import Path

NB_DIR, OUT_DIR = Path(sys.argv[1]), Path(sys.argv[2])
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.load(open(NB_DIR / name, encoding='utf-8'))


def cell_src(nb, idx):
    c = nb['cells'][idx]
    assert c['cell_type'] == 'code', (idx, c['cell_type'])
    return ''.join(c['source'])


def edit(src, old, new, count=1):
    n = src.count(old)
    assert n == count, f'expected {count}x, found {n}x: {old[:70]!r}'
    return src.replace(old, new)


def common_setup(src):
    src = edit(src, "ROOT = '/content/drive/MyDrive/IDS_Research'\n",
               "ROOT = '/content/drive/MyDrive/IDS_Research_revision'   # Tier B: the COPY, never the original\n")
    src, n1 = re.subn(r"CKPT\s*=\s*f'\{ROOT\}/checkpoints'",
                      "CKPT   = f'{ROOT}/checkpoints/tierB'        # Tier B: own folder, originals untouched", src)
    src, n2 = re.subn(r"OUT\s*=\s*f'\{ROOT\}/outputs'",
                      "OUT    = f'{ROOT}/outputs/revision_tierB'   # Tier B: own folder", src)
    assert n1 == 1 and n2 == 1, (n1, n2)
    src = edit(src, "CONFIG = json.load(open(f'{ROOT}/config.json'))\n",
               "CONFIG = json.load(open(f'{ROOT}/config.json'))\n"
               "assert ROOT.rstrip('/').endswith('IDS_Research_revision'), 'Run on the COPY only.'\n")
    return src


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None,
            'outputs': [], 'source': text}


def write(nb_src, cells, name):
    nb = copy.deepcopy(nb_src)
    nb['cells'] = cells
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    nb.get('metadata', {}).pop('widgets', None)
    with open(OUT_DIR / name, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print('wrote', OUT_DIR / name, f'({len(cells)} cells)')


AFTER_ROUND_1 = ("**After the first round/epoch prints, compare its time with the estimate above.** "
                 "If it is far off (for example 3x), stop the cell and tell Claude. "
                 "If the session disconnects, run all cells again: finished runs are skipped and "
                 "an unfinished run resumes from its last saved round.")

# =============================================================================
# B1: FedAvg / FedProx with seeds 43 and 44 (copy of NB03)
# =============================================================================
nb = load('03_federated_learning.ipynb')
s2 = common_setup(cell_src(nb, 2))
s2 = edit(s2, "USE_AMP = bool(CONFIG.get('USE_AMP', True)) and DEVICE.type == 'cuda' \\\n"
              "          and torch.cuda.is_bf16_supported()\n",
          "# Tier B: bf16 only where it is NATIVE (compute capability >= 8: A100, L4).\n"
          "# On a T4, is_bf16_supported() can be True while bf16 is EMULATED, which NB 06\n"
          "# measured at ~40x slower than fp32. Same rule as NB 06.\n"
          "_CAP = torch.cuda.get_device_capability() if DEVICE.type == 'cuda' else (0, 0)\n"
          "USE_AMP = bool(CONFIG.get('USE_AMP', True)) and DEVICE.type == 'cuda' \\\n"
          "          and _CAP[0] >= 8 and torch.cuda.is_bf16_supported()\n")
s8 = edit(cell_src(nb, 8), "federated_{ds_name}_{aggregation}_", "federated_{ds_name}_{aggregation}_s{SEED}_", count=4)
b1_run = '''# ---- Tier B1 runs: BoT-IoT only, seeds 43 and 44 (seed 42 = the submitted E2 runs) ----
from sklearn.metrics import classification_report
B1_RUNS = [(43, 'fedavg'), (43, 'fedprox'), (44, 'fedavg'), (44, 'fedprox')]

for SEED, _agg in B1_RUNS:
    _tag = f'federated_botiot_{_agg}_s{SEED}'
    if os.path.exists(f'{OUT}/{_tag}_metrics.json'):
        print('[SKIP] already finished:', _tag)
        continue
    CONFIG['AGGREGATION'] = _agg
    CONFIG['RANDOM_SEED'] = SEED
    torch.manual_seed(SEED); np.random.seed(SEED)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    print(f'\\n{"#" * 65}\\n# B1  {_tag}\\n{"#" * 65}')
    _r = train_federated('botiot')
    # _r = (model, history, metrics, meta, X_val, y_val, X_test, y_test, y_pred_test)
    print(classification_report(_r[7], _r[8], target_names=_r[3]['class_names'],
                                digits=4, zero_division=0))
    del _r; gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
print('B1 finished. Results:', OUT)
'''
write(nb, [
    md("# Tier B1: FedAvg and FedProx with seeds 43 and 44 (BoT-IoT)\n\n"
       "Copy of `03_federated_learning.ipynb` (experiment E2), built by `build_tierB_notebooks.py`. "
       "Same data split, model, 60 rounds x 5 local epochs, batch 256, selection by validation loss. "
       "Only the training seed changes (43, 44); the seed-42 runs are the submitted ones.\n\n"
       "**Runtime:** L4 GPU (bf16 is native there, as on the A100 used for E2). On a T4 this notebook "
       "runs in fp32 instead (the emulated-bf16 path is switched off).\n\n"
       "**Estimate:** 4 runs, about 17-34 T4-hours in total (each round prints its time and an ETA).\n\n"
       "**Outputs:** `checkpoints/tierB/federated_botiot_<agg>_s<seed>_*`, "
       "`outputs/revision_tierB/federated_botiot_<agg>_s<seed>_metrics.json`.\n\n" + AFTER_ROUND_1),
    code(s2), code(cell_src(nb, 4)), code(cell_src(nb, 6)), code(s8), code(b1_run),
], 'B1_fedavg_fedprox_seeds.ipynb')

# =============================================================================
# B2: SMOTE ablation (copy of NB06, variant 'full' only, training set swapped)
# =============================================================================
nb = load('06_experiment_runner.ipynb')
s2 = common_setup(cell_src(nb, 2))
s2 = edit(s2, "ABL_VARIANTS = ['full', 'no_attention', 'no_cnn', 'no_bilstm', 'unidirectional']",
          "ABL_VARIANTS = ['full']   # Tier B2: only the proposed model; arms differ in the TRAINING data\n"
          "B2_ARMS      = ['a', 'b']  # a = no resampling + class-weighted loss; b = reduced SMOTE (B2_prepare_data.py)\n"
          "B2_ARM       = None")
s6 = '''# ---- Tier B2 data: validation/test exactly as in every other experiment ------
# The training set of each arm comes from B2_prepare_data.py (run it first, on CPU).
_vt   = np.load(f'{PROC}/{ABL_DATASET}/val_test.npz')
X_VA, Y_VA = _vt['X_val'].astype(np.float32),  _vt['y_val'].astype(np.int64)
X_TE, Y_TE = _vt['X_test'].astype(np.float32), _vt['y_test'].astype(np.int64)
META  = json.load(open(f'{PROC}/{ABL_DATASET}/meta.json'))
CLASS_NAMES = META['class_names']
B2_TRAIN_FILE = {'a': 'train_unbalanced.npz', 'b': 'train_smote10x.npz'}


def to_device_if_fits(X, y, tag, reserve=0.5):
    """Mirror of NB 02's make_tensor_ds: VRAM-resident when it fits, else CPU."""
    xb = torch.from_numpy(X).float()
    yb = torch.from_numpy(y).long()
    need = xb.element_size()*xb.nelement() + yb.element_size()*yb.nelement()
    on_gpu = False
    if GPU_RESIDENT:
        free, _ = torch.cuda.mem_get_info()
        if need < free * reserve:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            on_gpu = True
    print(f'    [{tag}] {need/1e9:.2f} GB -> '
          f'{"VRAM resident" if on_gpu else "CPU (VRAM tight or disabled)"}')
    return xb, yb, on_gpu


def load_arm(arm):
    """Load the training set of one arm into the globals train_one() reads."""
    global B2_ARM, X_TR, Y_TR, X_TR_T, Y_TR_T, TRAIN_ON_GPU, N_TRAIN, STEPS_PER_EPOCH, CLASS_WEIGHTS
    for _name in ('X_TR_T', 'Y_TR_T'):
        globals().pop(_name, None)
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    d = np.load(f'{PROC}/{ABL_DATASET}/tierB/{B2_TRAIN_FILE[arm]}')
    X_TR, Y_TR = d['X'].astype(np.float32), d['y'].astype(np.int64)
    B2_ARM = arm
    counts = np.bincount(Y_TR, minlength=META['num_classes'])
    # Arm a: inverse-frequency class weights, w_c = N / (C * n_c). Arm b: none.
    CLASS_WEIGHTS = (counts.sum() / (len(counts) * counts)).astype(np.float32) if arm == 'a' else None
    X_TR_T, Y_TR_T, TRAIN_ON_GPU = to_device_if_fits(X_TR, Y_TR, f'train arm {arm}')
    N_TRAIN = len(Y_TR)
    STEPS_PER_EPOCH = (N_TRAIN + ABL_BATCH - 1) // ABL_BATCH
    print(f'[B2 arm {arm}] train={N_TRAIN:,}  per class={dict(zip(CLASS_NAMES, counts.tolist()))}')
    if CLASS_WEIGHTS is not None:
        print('            class weights=', dict(zip(CLASS_NAMES, np.round(CLASS_WEIGHTS, 3).tolist())))
    print(f'            {STEPS_PER_EPOCH:,} steps/epoch at batch {ABL_BATCH}')


X_VA_T, Y_VA_T, _VAL_ON_GPU = to_device_if_fits(X_VA, Y_VA, 'val')
print(f'val={len(Y_VA):,}  test={len(Y_TE):,}  (same split as all experiments)')
'''
s10 = cell_src(nb, 10)
s10 = edit(s10, "tag         = f'abl_{ds_name}_{variant}_s{seed}'",
           "tag         = f'smoteabl_{ds_name}_{B2_ARM}_s{seed}'   # Tier B2")
s10 = edit(s10, "    criterion = nn.CrossEntropyLoss()\n",
           "    criterion = nn.CrossEntropyLoss(   # Tier B2: class-weighted in arm a only\n"
           "        weight=None if CLASS_WEIGHTS is None else torch.tensor(CLASS_WEIGHTS, device=DEVICE))\n")
s10 = edit(s10, "'dataset': ds_name, 'variant': variant, 'seed': seed,",
           "'dataset': ds_name, 'variant': variant, 'arm': B2_ARM, 'seed': seed,")
b2_run = '''# ---- Tier B2 runs: 2 arms x seeds 42, 43, 44 --------------------------------
# Reference: the E5 'full' runs (abl_botiot_full_s42..s44), same loop on the full-SMOTE data.
for _arm in B2_ARMS:
    _todo = [s for s in ABL_SEEDS
             if not os.path.exists(f'{OUT}/smoteabl_{ABL_DATASET}_{_arm}_s{s}_metrics.json')]
    if not _todo:
        print(f'[SKIP] arm {_arm}: all seeds finished'); continue
    load_arm(_arm)
    for _seed in _todo:
        train_one('full', _seed)
print('B2 finished. Results:', OUT)
'''
write(nb, [
    md("# Tier B2: SMOTE ablation (BoT-IoT, centralised, seeds 42-44)\n\n"
       "Copy of `06_experiment_runner.ipynb` (experiment E5), built by `build_tierB_notebooks.py`. "
       "Same model (`full`), same loop (<=40 epochs, patience 8, selection by validation macro-F1), "
       "same validation and test sets. Only the **training data** changes:\n\n"
       "* **arm a**: no under-sampling, no SMOTE; class-weighted cross-entropy (w_c = N / (C n_c));\n"
       "* **arm b**: the original under-sampling, but SMOTE grows each minority class only to "
       "min(10 x its real count, the under-sampled majority).\n\n"
       "The reference is E5 `full` (seeds 42-44) on the original full-SMOTE data.\n\n"
       "**Before this notebook:** run `B2_prepare_data.py` once (CPU runtime is enough).\n\n"
       "**Runtime:** L4 or A100 (bf16 native) or T4 (fp32). **Estimate:** about 3-8 T4-hours for 6 runs; "
       "the first epoch prints a `[COST]` line.\n\n" + AFTER_ROUND_1),
    code(s2), code(cell_src(nb, 4)), code(s6), code(cell_src(nb, 8)), code(s10), code(b2_run),
], 'B2_smote_ablation.ipynb')

# =============================================================================
# B3: server-side update-norm bounding vs the 20% update boost (copy of NB05)
# =============================================================================
nb = load('05_robustness.ipynb')
s2 = common_setup(cell_src(nb, 2))
s12 = cell_src(nb, 12)
s12 = edit(s12, "def train_robust(ds_name, attack_type, n_malicious, use_dp):",
           "def update_norm(global_sd, sd):\n"
           "    \"\"\"L2 norm of a client update (floating-point tensors only).\"\"\"\n"
           "    return float(torch.sqrt(sum(((sd[k].float() - global_sd[k].float()) ** 2).sum()\n"
           "                                for k in sd if torch.is_floating_point(sd[k]))))\n\n\n"
           "def bound_update(global_sd, sd, M):\n"
           "    \"\"\"Scale the update w - w_global down to norm <= M (Sun et al. 2019).\n"
           "    Integer buffers are copied unchanged, as in scale_update().\"\"\"\n"
           "    s = min(1.0, M / (update_norm(global_sd, sd) + 1e-12))\n"
           "    return {k: (global_sd[k] + s * (v - global_sd[k])) if torch.is_floating_point(v) else v.clone()\n"
           "            for k, v in sd.items()}\n\n\n"
           "def train_robust(ds_name, attack_type, n_malicious, use_dp, bound=None):\n"
           "    \"\"\"Tier B3: bound='calibrate' -> M_t = median update norm of the round (clean\n"
           "    control: every client honest); bound=list -> fixed per-round schedule M_t taken\n"
           "    from the clean control (the server's estimate of a normal honest update).\"\"\"\n"
           "    assert bound == 'calibrate' or isinstance(bound, list), 'B3 always bounds'")
s12 = edit(s12, "run_tag  = f'rob_{ds_name}_{dp_tag}_{attack_type}_{n_malicious}'",
           "run_tag  = f'rob_{ds_name}_{dp_tag}_{attack_type}_{n_malicious}_bounded'   # Tier B3")
s12 = edit(s12, "        global_model.load_state_dict(\n"
                "            {k: v.to(DEVICE) for k, v in fedavg_aggregate(global_sd, client_sds, sizes).items()})\n",
           "        # ---- Tier B3: server-side update-norm bounding, after any attack ----\n"
           "        _norms = [update_norm(global_sd, sd) for sd in client_sds]\n"
           "        _M = float(np.median(_norms)) if bound == 'calibrate' else float(bound[rnd - 1])\n"
           "        client_sds = [bound_update(global_sd, sd, _M) for sd in client_sds]\n"
           "        history.setdefault('round_update_norms', []).append(\n"
           "            [{'client': int(c), 'malicious': int(c) in malicious, 'norm': n}\n"
           "             for c, n in zip(selected, _norms)])\n"
           "        history.setdefault('round_bound_M', []).append(_M)\n"
           "        print(f'    [bound] M={_M:.4f}  norms=' + ', '.join(\n"
           "            f'{int(c)}{\"*\" if int(c) in malicious else \"\"}:{n:.3f}' for c, n in zip(selected, _norms)))\n"
           "        global_model.load_state_dict(\n"
           "            {k: v.to(DEVICE) for k, v in fedavg_aggregate(global_sd, client_sds, sizes).items()})\n")
s12 = edit(s12, "    with open(f'{OUT}/{run_tag}_metrics.json', 'w') as f:\n        json.dump(metrics, f, indent=2)\n",
           "    with open(f'{OUT}/{run_tag}_metrics.json', 'w') as f:\n        json.dump(metrics, f, indent=2)\n"
           "    with open(f'{CKPT}/{run_tag}_history.json', 'w') as f:   # Tier B3: keeps M_t and norms\n"
           "        json.dump(history, f, indent=2)\n")
b3_run = '''# ---- Tier B3 runs: BoT-IoT, DP off, seed 42 (as E7) ----------------------------
# 1) clean control under the defence; it also calibrates M_t (median honest norm per round)
# 2) one boosting client (x GRAD_SCALE, 20% of clients) under the same M_t schedule
_ctl = 'rob_botiot_dpoff_none_0_bounded'
if not os.path.exists(f'{OUT}/{_ctl}_metrics.json'):
    train_robust('botiot', 'none', 0, False, bound='calibrate')
SCHEDULE = json.load(open(f'{CKPT}/{_ctl}_history.json'))['round_bound_M']
assert len(SCHEDULE) == ROB_ROUNDS, (len(SCHEDULE), ROB_ROUNDS)
with open(f'{OUT}/b3_norm_schedule.json', 'w') as f:
    json.dump(SCHEDULE, f, indent=2)
print('M_t schedule:', [round(m, 4) for m in SCHEDULE])

_atk = 'rob_botiot_dpoff_grad_scale_1_bounded'
if not os.path.exists(f'{OUT}/{_atk}_metrics.json'):
    train_robust('botiot', 'grad_scale', 1, False, bound=SCHEDULE)

# Side by side with the submitted, unbounded E7 runs
for _new, _old in [(_ctl, 'rob_botiot_dpoff_none_0'), (_atk, 'rob_botiot_dpoff_grad_scale_1')]:
    _n = json.load(open(f'{OUT}/{_new}_metrics.json'))['test']
    _o_path = f'{ROOT}/outputs/{_old}_metrics.json'
    _o = json.load(open(_o_path))['test'] if os.path.exists(_o_path) else None
    print(f'{_new:42s} Acc={_n["accuracy"]*100:6.2f}%  MacroF1={_n["macro_f1"]*100:6.2f}%'
          + (f'   | unbounded: Acc={_o["accuracy"]*100:6.2f}%  MacroF1={_o["macro_f1"]*100:6.2f}%' if _o else ''))
print('B3 finished. Results:', OUT)
'''
write(nb, [
    md("# Tier B3: server-side update-norm bounding against the update boost (BoT-IoT, DP off)\n\n"
       "Copy of `05_robustness.ipynb` (experiment E7), built by `build_tierB_notebooks.py`. "
       "Same model, data, 30 rounds x 5 local epochs, batch 512, seed 42, selection by validation macro-F1. "
       "New: before FedAvg, the server scales every client update to norm <= M_t (Sun et al. 2019).\n\n"
       "* **Run 1, clean control:** no attacker; M_t = median update norm of that round. This measures "
       "what the defence costs when nobody attacks and fixes the schedule M_t.\n"
       "* **Run 2, attack:** 1 of 5 clients boosts its update (x10, as in E7) every round; the server "
       "bounds with the schedule M_t from run 1.\n\n"
       "Why not the median of the attacked round? In E7 the attacker takes one of the two slots every "
       "round, so that median would sit halfway between the honest and the boosted update.\n\n"
       "**Runtime:** T4 or L4. **Estimate:** about 14 T4-hours for 2 runs.\n\n" + AFTER_ROUND_1),
    code(s2), code(cell_src(nb, 6)), code(cell_src(nb, 8)), code(cell_src(nb, 10)), code(s12), code(b3_run),
], 'B3_update_norm_bounding.ipynb')

# =============================================================================
# B4: DP clip-norm / learning-rate sensitivity (copy of NB04, accounting fixed)
# =============================================================================
nb = load('04_dp_and_adaptive_clipping.ipynb')
s2 = common_setup(cell_src(nb, 2))
s10 = cell_src(nb, 10)
s10 = edit(s10, "run_tag  = f'dp_{ds_name}_{dp_clipping}_{eps_tag}'",
           "run_tag  = f'dpsens_{ds_name}_C{CONFIG[\"MAX_GRAD_NORM\"]}_lr{CONFIG[\"LEARNING_RATE\"]}'   # Tier B4")
s10 = edit(s10, "          f'effective per-example noise σC/B={eff_noise:.3e}')\n",
           "          f'effective per-example noise σC/B={eff_noise:.3e}')\n"
           "    if rep_size == 211090 and total_steps == 8260 and abs(noise_mult - 0.8398) > 5e-3:\n"
           "        print(f'[WARN] noise_mult {noise_mult:.4f} differs from the 0.8398 computed on 12 Dec '\n"
           "              f'(Opacus {opacus.__version__}); tell Claude before continuing.')\n")
s10 = edit(s10, "    global_accountant = RDPAccountant()\n",
           "    # Tier B4 fix (code_audit.md §2c): ONE accountant PER CLIENT, as in NB 05.\n"
           "    # epsilon = the worst client's spend; a shared accountant over-counts.\n"
           "    accnts = {c: RDPAccountant() for c in range(n_clients)}\n\n"
           "    def _worst_eps():\n"
           "        spent = [a.get_epsilon(delta=CONFIG['DELTA']) for a in accnts.values() if a.history]\n"
           "        return float(max(spent)) if spent else 0.0\n"
           "    _acc_log_resumed = []\n")
s10 = edit(s10, "        for step_info in ckpt.get('accountant_steps', []):\n"
                "            accountant_add(global_accountant, **step_info)\n",
           "        _acc_log_resumed = list(ckpt.get('accountant_steps', []))\n"
           "        for _e in _acc_log_resumed:\n"
           "            _e = dict(_e)\n"
           "            accountant_add(accnts[_e.pop('client')], **_e)\n")
s10 = edit(s10, "    accountant_steps_log = []  # for checkpoint replay\n",
           "    # Tier B4 fix (code_audit.md §2d): keep the steps replayed on resume.\n"
           "    accountant_steps_log = _acc_log_resumed\n")
s10 = edit(s10, "            accountant_add(global_accountant, **step_info)\n"
                "            accountant_steps_log.append(step_info)\n",
           "            accountant_add(accnts[int(c)], **step_info)\n"
           "            accountant_steps_log.append(dict(client=int(c), **step_info))\n")
s10 = edit(s10, "        cumulative_eps = float(global_accountant.get_epsilon(delta=CONFIG['DELTA']))\n",
           "        cumulative_eps = _worst_eps()\n")
s10 = edit(s10, "        'actual_epsilon': cumulative_eps,\n",
           "        'actual_epsilon': float(max(history['round_epsilon'])),   # worst client, max over rounds\n"
           "        'clip_norm':      CONFIG['MAX_GRAD_NORM'],\n"
           "        'learning_rate':  CONFIG['LEARNING_RATE'],\n"
           "        'local_epochs':   CONFIG['LOCAL_EPOCHS'],\n")
b4_run = '''# ---- Tier B4 runs: BoT-IoT, flat clipping, target eps = 2, short schedule -------
# R = 10 rounds x E = 2 local epochs, B = 512 -> T = 8,260 steps for the smallest
# client; sigma is recalibrated by get_noise_multiplier (expected 0.8398).
from sklearn.metrics import classification_report
DP_ROUNDS = 10
CONFIG['LOCAL_EPOCHS'] = 2
B4_RUNS = [(1.0, 1e-3),                 # baseline at the short schedule
           (0.5, 1e-3), (2.0, 1e-3),    # clipping norm C
           (1.0, 5e-4), (1.0, 2e-3)]    # learning rate

for _C, _lr in B4_RUNS:
    CONFIG['MAX_GRAD_NORM'] = _C
    CONFIG['LEARNING_RATE'] = _lr
    _tag = f'dpsens_botiot_C{_C}_lr{_lr}'
    if os.path.exists(f'{OUT}/{_tag}_metrics.json'):
        print('[SKIP] already finished:', _tag)
        continue
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f'\\n{"#" * 65}\\n# B4  {_tag}\\n{"#" * 65}')
    _r = train_dp_federated('botiot', target_epsilon=2.0, dp_clipping='flat')
    # _r = (model, history, metrics, meta, X_val, y_val, X_test, y_test, y_pred_test)
    print(classification_report(_r[7], _r[8], target_names=_r[3]['class_names'],
                                digits=4, zero_division=0))
    print(f'[B4] {_tag}: eps (worst client) = {_r[2]["actual_epsilon"]:.4f}  (target 2.0)')
    del _r; gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
print('B4 finished. Results:', OUT)
'''
write(nb, [
    md("# Tier B4: DP clipping-norm and learning-rate sensitivity (BoT-IoT, flat clipping, target ε = 2)\n\n"
       "Copy of `04_dp_and_adaptive_clipping.ipynb` (experiment E3), built by `build_tierB_notebooks.py`. "
       "Same model, data, batch 512, flat clipping, selection by validation loss, on a shorter schedule "
       "(10 rounds x 2 local epochs). Five runs: C in {0.5, 1, 2} at lr = 1e-3, and lr in {5e-4, 2e-3} at C = 1.\n\n"
       "**Privacy accounting is fixed here** (code_audit.md §2c-2d): one RDP accountant per client "
       "(as in NB 05), and the steps replayed on resume are kept. Reported ε = the worst client's spend.\n\n"
       "**Runtime:** T4 or L4 (DP training is fp32; an A100 gains little). "
       "**Estimate:** about 22 T4-hours for 5 runs.\n\n" + AFTER_ROUND_1),
    code(s2), code(cell_src(nb, 4)), code(cell_src(nb, 6)), code(cell_src(nb, 8)), code(s10), code(b4_run),
], 'B4_dp_sensitivity.ipynb')
print('all four notebooks built')
