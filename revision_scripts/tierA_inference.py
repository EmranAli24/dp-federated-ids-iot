"""Tier A -- inference only, NO training (PONE-D-26-52909 revision).

Run in Colab on the COPY of the Drive folder (never on the original):
    from google.colab import drive; drive.mount('/content/drive')
    !python /content/drive/MyDrive/IDS_Research_revision/revision_scripts/tierA_inference.py --timing-only
    # read the projected time, then:
    !python /content/drive/MyDrive/IDS_Research_revision/revision_scripts/tierA_inference.py

What it does (all on the saved checkpoints, fp32, no autocast):
  1. Prints the exact package versions of THIS runtime (for the Methods line;
     note: the training runtime may have differed -- see the notebook outputs).
  2. Times one model on 20,000 test rows and projects the whole run.
  3. For every run (central, FedAvg/FedProx, DP sweep, ablation, robustness):
       - test-set predictions, saved to outputs/revision_tierA/preds/<run>.npz
         (these are the "predictions" to deposit with the code);
       - accuracy, macro-F1, weighted-F1, kappa, MCC, per-class P/R/F1;
       - the confusion matrix with COUNTS;
       - 95% bootstrap CIs (B=2000) for macro-F1 and per-class P/R/F1.
         The bootstrap resamples the confusion-matrix cells from a multinomial,
         which is equivalent to resampling test rows because every metric here
         depends only on the confusion matrix.
  4. Train/test exact-duplicate count per dataset, and every metric re-scored on
     the de-duplicated test set (test rows that also occur in a training shard
     are removed).
Outputs: outputs/revision_tierA/{versions.json, timing.txt, metrics_all.json,
         metrics_all.csv, duplicates.json, preds/*.npz}
"""
import argparse, glob, json, os, platform, sys, time
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/content/drive/MyDrive/IDS_Research_revision')
ap.add_argument('--timing-only', action='store_true')
ap.add_argument('--boot', type=int, default=2000)
ap.add_argument('--eval-bs', type=int, default=8192)
ap.add_argument('--tierB', action='store_true',
                help='re-score the Tier B models in checkpoints/tierB/ instead of the 47 reported runs')
args = ap.parse_args()

ROOT = args.root
assert not ROOT.rstrip('/').endswith('/IDS_Research'), 'Run on the COPY, not the original folder.'

# Opacus is needed to rebuild the DP / robustness models (DPLSTM). Colab does not ship it.
# Install the version the original runs used (NB04/NB05 printed "Opacus : 1.6.0") into
# THIS interpreter (sys.executable), so a `!pip` that points at another Python cannot miss.
OPACUS_VERSION = '1.6.0'
try:
    import opacus  # noqa: F401
except ModuleNotFoundError:
    import subprocess
    print(f'[SETUP] Opacus not found -> installing opacus=={OPACUS_VERSION} into {sys.executable}', flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', f'opacus=={OPACUS_VERSION}'])
    import importlib; importlib.invalidate_caches()
    import opacus  # noqa: F401
if opacus.__version__ != OPACUS_VERSION:
    print(f'[WARN] opacus {opacus.__version__} installed; the original runs used {OPACUS_VERSION}', flush=True)
print(f'[SETUP] opacus {opacus.__version__} | torch {torch.__version__} | python {sys.executable}', flush=True)
sys.path.append(f'{ROOT}/lib')
from fl_ids_lib import build_model, BahdanauAttention   # noqa: E402

CONFIG = json.load(open(f'{ROOT}/config.json'))
PROC, CKPT = f'{ROOT}/processed', f'{ROOT}/checkpoints'
OUT = f'{ROOT}/outputs/revision_tierB/rescored' if args.tierB else f'{ROOT}/outputs/revision_tierA'
os.makedirs(f'{OUT}/preds', exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = False      # strict fp32
torch.backends.cudnn.allow_tf32 = False

# ---------------------------------------------------------------- 1. versions
def _ver(mod):
    try:
        m = __import__(mod); return getattr(m, '__version__', 'unknown')
    except Exception as e:
        return f'not installed ({type(e).__name__})'
versions = {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
for mod in ('numpy', 'pandas', 'sklearn', 'imblearn', 'opacus', 'matplotlib', 'seaborn', 'scipy'):
    versions[mod] = _ver(mod)
json.dump(versions, open(f'{OUT}/versions.json', 'w'), indent=2)
print('VERSIONS (this runtime):', json.dumps(versions, indent=1))

from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,  # noqa: E402
                             f1_score, matthews_corrcoef, precision_recall_fscore_support)

# ------------------------------------------------- model builders (all 3 families)
class AblationModel(nn.Module):
    """Verbatim copy of the NB06 ablation model (same parameter names)."""
    def __init__(self, input_dim, num_classes, config, variant='full'):
        super().__init__()
        self.variant = variant
        f, k = config['CNN_FILTERS'], config['CNN_KERNEL_SIZE']
        u, d, du = config['LSTM_UNITS'], config['DROPOUT_RATE'], config['DENSE_UNITS']
        self.use_cnn, self.use_rnn = variant != 'no_cnn', variant != 'no_bilstm'
        self.use_attn, bidir = variant != 'no_attention', variant != 'unidirectional'
        if self.use_cnn:
            self.conv = nn.Conv1d(1, f, k, padding=k // 2); self.bn_conv = nn.BatchNorm1d(f); feat = f
        else:
            feat = 1
        if self.use_rnn:
            self.rnn = nn.LSTM(feat, u, batch_first=True, bidirectional=bidir)
            ctx = u * (2 if bidir else 1); self.ln = nn.LayerNorm(ctx)
        else:
            ctx = feat
        if self.use_attn:
            self.attention = BahdanauAttention(ctx)
        self.dense, self.dropout, self.out = nn.Linear(ctx, du), nn.Dropout(d), nn.Linear(du, num_classes)

    def forward(self, x):
        if self.use_cnn:
            x = self.bn_conv(torch.relu(self.conv(x.unsqueeze(1)))).permute(0, 2, 1)
        else:
            x = x.unsqueeze(-1)
        if self.use_rnn:
            x, _ = self.rnn(x); x = self.ln(x)
        ctx = self.attention(x)[0] if self.use_attn else x.mean(dim=1)
        return self.out(self.dropout(torch.relu(self.dense(ctx))))


def make_dp_model(input_dim, num_classes):
    """Same as NB04/NB05: Opacus ModuleValidator.fix (GroupNorm + DPLSTM)."""
    from opacus.validators import ModuleValidator
    m = build_model(input_dim, num_classes, CONFIG)
    if ModuleValidator.validate(m, strict=False):
        m = ModuleValidator.fix(m)
    return m


def strip(sd):
    return {k.replace('_module.', ''): v for k, v in sd.items()}


def load_model(sd, input_dim, num_classes, family):
    """Try the expected architecture first; accept only a STRICT key/shape match."""
    sd = strip(sd)
    cands = {'plain': lambda: build_model(input_dim, num_classes, CONFIG),
             'dp': lambda: make_dp_model(input_dim, num_classes)}
    for v in ('full', 'no_attention', 'no_cnn', 'no_bilstm', 'unidirectional'):
        cands[f'abl_{v}'] = (lambda v=v: AblationModel(input_dim, num_classes, CONFIG, v))
    order = [family] + [c for c in cands if c != family]
    for name in order:
        m = cands[name]()
        try:
            m.load_state_dict(sd, strict=True)
            return m.to(DEVICE).eval(), name
        except (RuntimeError, KeyError):
            continue
    raise RuntimeError('no architecture matched this state dict')


def find_runs_tierB():
    """(tag, dataset, path, key, family) for the Tier B runs (checkpoints/tierB/)."""
    B, runs = f'{CKPT}/tierB', []
    for p in sorted(glob.glob(f'{B}/federated_*_model.pt')):          # B1 (NB03 format)
        runs.append((os.path.basename(p)[:-9], 'botiot', p, 'model_state_dict', 'plain'))
    for p in sorted(glob.glob(f'{B}/smoteabl_*_model.pt')):           # B2 (NB06 format, bare)
        runs.append((os.path.basename(p)[:-9], 'botiot', p, None, 'abl_full'))
    for p in sorted(glob.glob(f'{B}/rob_*_bounded_checkpoint.pt')):   # B3 (NB05 format)
        runs.append((os.path.basename(p)[:-14], 'botiot', p, 'best_state', 'dp'))
    for p in sorted(glob.glob(f'{B}/dpsens_*_model.pt')):             # B4 (NB04 format)
        runs.append((os.path.basename(p)[:-9], 'botiot', p, 'model_state_dict', 'dp'))
    return runs


def find_runs():
    """(tag, dataset, path, key, family) for every reported run."""
    if args.tierB:
        return find_runs_tierB()
    runs = []
    for ds in ('botiot', 'nbaiot'):
        runs.append((f'central_{ds}', ds, f'{CKPT}/central_{ds}_model.pt', 'model_state_dict', 'plain'))
        for agg in ('fedavg', 'fedprox'):
            runs.append((f'federated_{ds}_{agg}', ds, f'{CKPT}/federated_{ds}_{agg}_model.pt', 'model_state_dict', 'plain'))
    for p in sorted(glob.glob(f'{CKPT}/dp_*_model.pt')):
        tag = os.path.basename(p)[:-9]; runs.append((tag, tag.split('_')[1], p, 'model_state_dict', 'dp'))
    for p in sorted(glob.glob(f'{CKPT}/abl_*.pt')):
        b = os.path.basename(p)
        if b.endswith('_checkpoint.pt') or b.endswith('_resume.pt'):
            continue
        tag = b[:-3].replace('_model', '')
        var = next(v for v in ('no_attention', 'no_cnn', 'no_bilstm', 'unidirectional', 'full') if f'_{v}_' in tag + '_')
        runs.append((tag, 'botiot', p, None, f'abl_{var}'))
    for p in sorted(glob.glob(f'{CKPT}/rob_*_checkpoint.pt')):
        tag = os.path.basename(p)[:-14]; runs.append((tag, tag.split('_')[1], p, 'best_state', 'dp'))
    return runs


def get_sd(path, key):
    try:
        ck = torch.load(path, map_location='cpu', weights_only=True)   # tensors + plain data only
    except Exception as e:   # e.g. a numpy scalar in the stored history; these are the project's own files
        print(f'  [note] {os.path.basename(path)}: weights_only load refused ({type(e).__name__}); '
              f'loading as a full checkpoint (own, trusted file)')
        ck = torch.load(path, map_location='cpu', weights_only=False)
    if key is None:                      # NB06 saves the bare best_state dict
        return ck if 'model_state_dict' not in ck else ck['model_state_dict']
    return ck[key]


@torch.no_grad()
def predict(model, X):
    out, t = [], torch.from_numpy(X)
    for i in range(0, len(t), args.eval_bs):
        out.append(model(t[i:i + args.eval_bs].to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def load_split(ds):
    vt = np.load(f'{PROC}/{ds}/val_test.npz')
    meta = json.load(open(f'{PROC}/{ds}/meta.json'))
    return vt['X_test'].astype(np.float32), vt['y_test'].astype(np.int64), meta


# ------------------------------------------------------------- metrics + bootstrap
def metrics_from_cm(cm):
    cm = cm.astype(np.float64); tp = np.diag(cm)
    pred, true = cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1, f1.mean()


def bootstrap(cm, B, seed=12345):
    rng = np.random.default_rng(seed)
    n, C = int(cm.sum()), cm.shape[0]
    draws = rng.multinomial(n, cm.ravel() / n, size=B).reshape(B, C, C)
    P, R, F, M = zip(*(metrics_from_cm(d) for d in draws))
    q = lambda a: np.percentile(np.asarray(a), [2.5, 97.5], axis=0)
    return {'macro_f1_ci': q(M).tolist(), 'precision_ci': q(P).T.tolist(),
            'recall_ci': q(R).T.tolist(), 'f1_ci': q(F).T.tolist()}


def full_metrics(y, yp, names, B):
    C = len(names); cm = confusion_matrix(y, yp, labels=list(range(C)))
    p, r, f, s = precision_recall_fscore_support(y, yp, labels=list(range(C)), zero_division=0)
    res = {'n_test': int(len(y)), 'accuracy': float(accuracy_score(y, yp)),
           'macro_f1': float(f1_score(y, yp, average='macro', zero_division=0)),
           'weighted_f1': float(f1_score(y, yp, average='weighted', zero_division=0)),
           'cohen_kappa': float(cohen_kappa_score(y, yp)), 'mcc': float(matthews_corrcoef(y, yp)),
           'class_names': list(names), 'confusion_matrix': cm.tolist(),
           'per_class': {names[i]: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]),
                                        support=int(s[i]), tp=int(cm[i, i]),
                                        fp=int(cm[:, i].sum() - cm[i, i]), fn=int(cm[i].sum() - cm[i, i]))
                         for i in range(C)}}
    if B:
        res['bootstrap'] = bootstrap(cm, B)
    return res


# ------------------------------------------------------------------ duplicates
def row_hash(X):
    import pandas as pd
    return pd.util.hash_pandas_object(pd.DataFrame(np.ascontiguousarray(X)), index=False).to_numpy()


def duplicate_mask(ds, X_test):
    """True for test rows that occur EXACTLY in any training shard (after scaling)."""
    meta = json.load(open(f'{PROC}/{ds}/meta.json'))
    train_h = np.concatenate([row_hash(np.load(f'{PROC}/{ds}/client_{i}.npz')['X'].astype(np.float32))
                              for i in range(meta['num_clients'])])
    th = row_hash(X_test)
    dup = np.isin(th, train_h)     # 64-bit row hashes: a chance collision is negligible at these sizes
    return dup, th, train_h


# ======================================================================= main
runs = [r for r in find_runs() if os.path.exists(r[2])]
missing = [r[0] for r in find_runs() if not os.path.exists(r[2])]
print(f'\n{len(runs)} runs found; missing: {missing or "none"}')

# ---- 2. timing first
X0, y0, meta0 = load_split(runs[0][1])
m0, fam0 = load_model(get_sd(runs[0][2], runs[0][3]), meta0['input_dim'], meta0['num_classes'], runs[0][4])
n_t = min(20000, len(X0)); predict(m0, X0[:2048])
if DEVICE.type == 'cuda': torch.cuda.synchronize()
t0 = time.time(); predict(m0, X0[:n_t])
if DEVICE.type == 'cuda': torch.cuda.synchronize()
sec_per_row = (time.time() - t0) / n_t
tot_rows = sum(len(np.load(f'{PROC}/{r[1]}/val_test.npz')['y_test']) for r in runs)
msg = (f'TIMING: {runs[0][0]} ({fam0}) {sec_per_row*1e6:.1f} us/row on {versions["gpu"]}; '
       f'{len(runs)} runs x test sets = {tot_rows:,} rows -> about {tot_rows*sec_per_row/60:.1f} min '
       f'of inference (DP models with DPLSTM are slower; add the bootstrap, about 1 min).')
print(msg); open(f'{OUT}/timing.txt', 'w').write(msg + '\n')
# ---- every checkpoint must open and match an architecture BEFORE the full run
bad = []
for tag, ds, path, key, fam in runs:
    try:
        _meta = json.load(open(f'{PROC}/{ds}/meta.json'))
        _, _arch = load_model(get_sd(path, key), _meta['input_dim'], _meta['num_classes'], fam)
        print(f'  [ok] {tag:42s} -> {_arch}')
    except Exception as e:
        bad.append(tag); print(f'  [FAIL] {tag}: {type(e).__name__}: {e}')
print(f'CHECKPOINTS: {len(runs) - len(bad)}/{len(runs)} open correctly' + (f'; FAILED: {bad}' if bad else ''))
if bad:
    sys.exit('Fix the failed checkpoints before the full run (tell Claude).')
if args.timing_only:
    sys.exit(0)

# ---- 3 + 4. all runs
splits, dups, results = {}, {}, {}
_partial = f'{OUT}/metrics_partial.json'
if os.path.exists(_partial):
    results = json.load(open(_partial)); print(f'[RESUME] {len(results)} runs already scored')
for tag, ds, path, key, fam in runs:
    if ds not in splits:
        splits[ds] = load_split(ds)
        dm, th, trh = duplicate_mask(ds, splits[ds][0])
        within = len(th) - len(np.unique(th))
        dups[ds] = {'n_test': int(len(th)), 'test_rows_also_in_train': int(dm.sum()),
                    'share': float(dm.mean()), 'duplicate_rows_within_test': int(within),
                    'by_class': {splits[ds][2]['class_names'][c]: int(dm[splits[ds][1] == c].sum())
                                 for c in range(splits[ds][2]['num_classes'])}}
        dups[ds]['_mask'] = dm
        print(f'[{ds}] duplicates:', {k: v for k, v in dups[ds].items() if k != '_mask'})
    X, y, meta = splits[ds]
    if tag in results and os.path.exists(f'{OUT}/preds/{tag}.npz'):
        continue
    t1 = time.time()
    model, arch = load_model(get_sd(path, key), meta['input_dim'], meta['num_classes'], fam)
    yp = predict(model, X)
    np.savez_compressed(f'{OUT}/preds/{tag}.npz', y_pred=yp.astype(np.int8), y_true=y.astype(np.int8))
    res = full_metrics(y, yp, meta['class_names'], args.boot)
    keep = ~dups[ds]['_mask']
    res['dedup'] = full_metrics(y[keep], yp[keep], meta['class_names'], 0)
    res.update(dataset=ds, checkpoint=os.path.basename(path), weights=key or 'best_state', architecture=arch)
    results[tag] = res
    json.dump(results, open(_partial, 'w'), indent=2)   # saved after every run
    print(f'{tag:42s} {arch:18s} acc={res["accuracy"]*100:6.2f} macroF1={res["macro_f1"]*100:6.2f} '
          f'CI=[{res["bootstrap"]["macro_f1_ci"][0]*100:.2f}, {res["bootstrap"]["macro_f1_ci"][1]*100:.2f}] '
          f'dedup macroF1={res["dedup"]["macro_f1"]*100:6.2f}  ({time.time()-t1:.0f}s)')
    del model
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

for ds in dups: dups[ds].pop('_mask')
json.dump(dups, open(f'{OUT}/duplicates.json', 'w'), indent=2)
json.dump(results, open(f'{OUT}/metrics_all.json', 'w'), indent=2)
with open(f'{OUT}/metrics_all.csv', 'w') as fh:
    fh.write('run,dataset,architecture,accuracy,macro_f1,macro_f1_lo,macro_f1_hi,weighted_f1,kappa,mcc,dedup_n,dedup_macro_f1\n')
    for t, r in results.items():
        lo, hi = r['bootstrap']['macro_f1_ci']
        fh.write(f'{t},{r["dataset"]},{r["architecture"]},{r["accuracy"]:.6f},{r["macro_f1"]:.6f},{lo:.6f},{hi:.6f},'
                 f'{r["weighted_f1"]:.6f},{r["cohen_kappa"]:.6f},{r["mcc"]:.6f},{r["dedup"]["n_test"]},{r["dedup"]["macro_f1"]:.6f}\n')
if args.tierB:
    print('Tier B: compare B1 with federated_botiot_* (seed 42), B2 with abl_botiot_full_s42-44, '
          'B3 with rob_botiot_dpoff_*, B4 among themselves (short schedule).')
print(f'\nDone. Results in {OUT}/  -- check: central/federated rows must equal outputs/backfill_*_metrics.json')
