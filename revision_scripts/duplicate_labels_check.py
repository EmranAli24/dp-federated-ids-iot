# =============================================================================
# Duplicate-label check (PONE-D-26-52909 revision, after Tier A). CPU only, ~minutes.
#
# Tier A found that 90,398 of 165,000 N-BaIoT test rows (54.8%) occur exactly in
# the training shards. This script answers WHY, without any model:
#   1. For every test row that also occurs in training: does the training set hold
#      the SAME label, a DIFFERENT label, or BOTH (one feature vector, several classes)?
#   2. How many identical feature vectors carry more than one label in training
#      (irreducible confusion: no classifier can separate them)?
#   3. A "lookup ceiling": predict each duplicated test row by the majority training
#      label of its feature vector -> best accuracy any model can reach on those rows.
#   4. Per-class row counts left after removing the duplicates (is the de-duplicated
#      macro-F1 stable?).
# Reads processed/<ds>/client_*.npz and val_test.npz (the same files Tier A used).
# Writes ONLY outputs/revision_tierA/duplicates_labels.json (new file, nothing overwritten).
#
# Colab:  !python /content/drive/MyDrive/IDS_Research_revision/revision_scripts/duplicate_labels_check.py
# =============================================================================
import argparse, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/content/drive/MyDrive/IDS_Research_revision')
ap.add_argument('--datasets', default='nbaiot,botiot')
args = ap.parse_args()
ROOT = args.root
assert not ROOT.rstrip('/').endswith('/IDS_Research'), 'Run on the COPY, not the original folder.'
PROC, OUT = f'{ROOT}/processed', f'{ROOT}/outputs/revision_tierA'
os.makedirs(OUT, exist_ok=True)
OUT_FILE = f'{OUT}/duplicates_labels.json'


def row_hash(X):
    # identical to tierA_inference.py, so the counts match duplicates.json
    return pd.util.hash_pandas_object(pd.DataFrame(np.ascontiguousarray(X)), index=False).to_numpy()


def check(ds):
    meta = json.load(open(f'{PROC}/{ds}/meta.json'))
    names, C = meta['class_names'], meta['num_classes']
    Xtr, ytr = [], []
    for i in range(meta['num_clients']):
        z = np.load(f'{PROC}/{ds}/client_{i}.npz')
        Xtr.append(z['X'].astype(np.float32)); ytr.append(z['y'].astype(np.int64))
    htr, ytr = row_hash(np.concatenate(Xtr)), np.concatenate(ytr)
    del Xtr
    vt = np.load(f'{PROC}/{ds}/val_test.npz')
    hte, yte = row_hash(vt['X_test'].astype(np.float32)), vt['y_test'].astype(np.int64)

    # label table of the training set: one row per (hash, label) with its count
    tab = pd.DataFrame({'h': htr, 'y': ytr}).value_counts().rename('n').reset_index()
    n_labels = tab.groupby('h')['y'].nunique()
    major = tab.sort_values('n', ascending=False).drop_duplicates('h').set_index('h')['y']
    multi = set(n_labels.index[n_labels > 1])
    pairs = set(zip(tab['h'].to_numpy(), tab['y'].to_numpy()))

    in_train = np.isin(hte, n_labels.index.to_numpy())
    same = np.array([(h, y) in pairs for h, y in zip(hte, yte)]) & in_train
    conflict = np.isin(hte, np.fromiter(multi, dtype=hte.dtype, count=len(multi))) if multi else np.zeros_like(in_train)
    only_other = in_train & ~same                       # vector seen in train, never with this label
    pred = np.where(in_train, pd.Series(hte).map(major).fillna(-1).to_numpy(), -1).astype(np.int64)
    look_ok = in_train & (pred == yte)

    per_class = {}
    for c in range(C):
        m = yte == c
        per_class[names[c]] = {
            'n_test': int(m.sum()), 'in_train': int((m & in_train).sum()),
            'in_train_same_label_only': int((m & same & ~conflict).sum()),
            'in_train_vector_has_several_labels': int((m & conflict).sum()),
            'in_train_only_other_label': int((m & only_other).sum()),
            'left_after_dedup': int((m & ~in_train).sum()),
            'lookup_ceiling_correct': int((m & look_ok).sum())}
    # which classes share identical vectors in training (top pairs)
    lab_sets = tab[tab['h'].isin(list(multi))].groupby('h')['y'].apply(lambda s: tuple(sorted(s)))
    top_sets = lab_sets.value_counts().head(10)
    res = {
        'n_train_rows': int(len(htr)), 'n_train_unique_vectors': int(len(n_labels)),
        'train_vectors_with_several_labels': int(len(multi)),
        'train_rows_on_such_vectors': int(np.isin(htr, np.fromiter(multi, dtype=htr.dtype, count=len(multi))).sum()) if multi else 0,
        'n_test': int(len(hte)), 'test_in_train': int(in_train.sum()),
        'test_in_train_same_label_only': int((same & ~conflict).sum()),
        'test_in_train_vector_has_several_labels': int(conflict.sum()),
        'test_in_train_only_other_label': int(only_other.sum()),
        'lookup_ceiling_accuracy_on_duplicated_rows': float(look_ok.sum() / max(1, in_train.sum())),
        'most_common_label_sets_in_train': {' + '.join(names[i] for i in k): int(v) for k, v in top_sets.items()},
        'per_class': per_class}
    return res


results = {}
for ds in [d.strip() for d in args.datasets.split(',') if d.strip()]:
    print(f'[{ds}] checking ...', flush=True)
    results[ds] = check(ds)
    r = results[ds]
    print(f"[{ds}] test rows also in train: {r['test_in_train']:,} of {r['n_test']:,}; "
          f"same label only {r['test_in_train_same_label_only']:,}; "
          f"vector has several labels {r['test_in_train_vector_has_several_labels']:,}; "
          f"only another label {r['test_in_train_only_other_label']:,}; "
          f"lookup ceiling on these rows {r['lookup_ceiling_accuracy_on_duplicated_rows']:.4f}")
    print(f"[{ds}] train vectors with several labels: {r['train_vectors_with_several_labels']:,} "
          f"({r['train_rows_on_such_vectors']:,} training rows)")
    for k, v in r['per_class'].items():
        print(f'   {k:18s} {v}')
json.dump(results, open(OUT_FILE, 'w'), indent=2)
print(f'\nDone. Wrote {OUT_FILE}. Send this whole output to Claude.')
