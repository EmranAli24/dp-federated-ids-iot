"""Training sets of the oversampling ablation (E10, BoT-IoT). CPU only.

Repeats the BoT-IoT part of 01_preprocessing.ipynb up to the scaler, with the same code
and seed, and writes two additional training sets (the original files are not changed):
  processed/botiot/tierB/train_unbalanced.npz  arm a: no under-sampling, no SMOTE
  processed/botiot/tierB/train_smote10x.npz    arm b: the original under-sampling, then
      SMOTE grows each minority class only to min(FACTOR x real count, majority)
  processed/botiot/tierB/b2_data_report.json   class counts and checks

The validation and test sets it produces must equal the saved processed/botiot/val_test.npz;
otherwise the split is not the one used in the article and the script stops.

Usage:  python B2_prepare_data.py --root <project_dir> [--factor 10]
"""
import argparse, glob, json, os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/content/drive/MyDrive/IDS_Research_revision')
ap.add_argument('--factor', type=int, default=10, help='arm b: SMOTE up to FACTOR x real count')
args = ap.parse_args()
ROOT = args.root
assert ROOT.rstrip('/').endswith('IDS_Research_revision'), \
    'Point --root at the working copy of the project folder (IDS_Research_revision).'

CONFIG = json.load(open(f'{ROOT}/config.json'))
SEED = CONFIG['RANDOM_SEED']
PROC = f'{ROOT}/processed/botiot'
DST = f'{PROC}/tierB'
os.makedirs(DST, exist_ok=True)
np.random.seed(SEED)

# ---- NB01 cell 7: load ------------------------------------------------------
csv_files = glob.glob(f'{ROOT}/raw/bot_iot/*.csv')
assert csv_files, 'no BoT-IoT CSV in raw/bot_iot'
print('CSV files:', [os.path.basename(f) for f in csv_files])
bot_df = pd.concat([pd.read_csv(f, sep=';') for f in csv_files], ignore_index=True)
print('Loaded shape:', bot_df.shape)

# ---- NB01 cell 9: nulls, label column ---------------------------------------
null_pct = bot_df.isnull().sum().sum() / bot_df.size * 100
if null_pct < 1.0:
    bot_df.dropna(inplace=True)
else:
    num_c = bot_df.select_dtypes(include='number').columns
    cat_c = bot_df.select_dtypes(include='object').columns
    bot_df[num_c] = bot_df[num_c].fillna(bot_df[num_c].median())
    bot_df[cat_c] = bot_df[cat_c].fillna(bot_df[cat_c].mode().iloc[0])
LABEL_COL = 'category' if 'category' in bot_df.columns else 'attack'

# ---- NB01 cell 11: columns, encoding, split, scaler -------------------------
drop_cols = [c for c in ['Unnamed: 0', 'pkSeqID', 'saddr', 'daddr', 'sport', 'dport',
                         'attack', 'subcategory'] if c in bot_df.columns]
bot_df.drop(columns=drop_cols, inplace=True)
le_bot = LabelEncoder()
bot_df['label'] = le_bot.fit_transform(bot_df[LABEL_COL])
if LABEL_COL != 'label':
    bot_df.drop(columns=[LABEL_COL], inplace=True)
cat_c = [c for c in bot_df.select_dtypes(include='object').columns if c != 'label']
if cat_c:
    bot_df = pd.get_dummies(bot_df, columns=cat_c, drop_first=True)
feature_names = [c for c in bot_df.columns if c != 'label']

X_bot = bot_df[feature_names].values.astype(np.float32)
y_bot = bot_df['label'].values.astype(np.int64)
del bot_df
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X_bot, y_bot, test_size=0.20, stratify=y_bot, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
del X_bot, y_bot, X_tmp, y_tmp
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_val = scaler.transform(X_val)
X_te = scaler.transform(X_te)
print(f'split: train={len(y_tr):,}  val={len(y_val):,}  test={len(y_te):,}')

# ---- Safety check against the saved split -----------------------------------
meta = json.load(open(f'{PROC}/meta.json'))
vt = np.load(f'{PROC}/val_test.npz')
checks = {
    'feature_names_match': feature_names == meta['feature_names'],
    'class_names_match': [str(c) for c in le_bot.classes_] == meta['class_names'],
    'y_val_equal': bool(np.array_equal(y_val, vt['y_val'])),
    'y_test_equal': bool(np.array_equal(y_te, vt['y_test'])),
    'X_val_close': bool(np.allclose(X_val, vt['X_val'], atol=1e-5)),
    'X_test_close': bool(np.allclose(X_te, vt['X_test'], atol=1e-5)),
}
print('checks:', checks)
assert all(checks.values()), 'The split differs from processed/botiot/val_test.npz.'

# ---- Arm a: the scaled training split as it is --------------------------------
before = Counter(y_tr.tolist())
np.savez(f'{DST}/train_unbalanced.npz', X=X_tr.astype(np.float32), y=y_tr.astype(np.int64))
print('arm a saved:', dict(sorted(before.items())))

# ---- Arm b: NB01 under-sampling, then reduced SMOTE -------------------------
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

counts = pd.Series(y_tr).value_counts()
maj_cls, maj_n = int(counts.index[0]), int(counts.iloc[0])
second_n = int(counts.iloc[1])
target = int(max(CONFIG['UNDERSAMPLE_RATIO'] * maj_n, second_n))   # as balance_train()
X_b, y_b = RandomUnderSampler(sampling_strategy={maj_cls: target},
                              random_state=SEED).fit_resample(X_tr, y_tr)
after_us = Counter(y_b.tolist())
strategy = {c: min(args.factor * n, target) for c, n in after_us.items() if n < target}
strategy = {c: t for c, t in strategy.items() if t > after_us[c]}
k_nb = max(1, min(5, min(after_us.values()) - 1))
X_b, y_b = SMOTE(sampling_strategy=strategy, k_neighbors=k_nb,
                 random_state=SEED).fit_resample(X_b, y_b)
after_b = Counter(y_b.tolist())
np.savez(f'{DST}/train_smote10x.npz', X=X_b.astype(np.float32), y=y_b.astype(np.int64))
print('arm b saved:', dict(sorted(after_b.items())))

names = meta['class_names']
report = {
    'seed': SEED, 'smote_factor': args.factor, 'undersample_target': target,
    'k_neighbors': k_nb, 'checks': checks,
    'train_rows': {'arm_a': int(len(y_tr)), 'arm_b': int(len(y_b)),
                   'original_full_smote': meta['sizes']['train_pre_split']},
    'class_counts': {
        'before_resampling': {names[c]: n for c, n in sorted(before.items())},
        'arm_b_after_undersampling': {names[c]: n for c, n in sorted(after_us.items())},
        'arm_b_after_smote': {names[c]: n for c, n in sorted(after_b.items())},
    },
}
json.dump(report, open(f'{DST}/b2_data_report.json', 'w'), indent=2)
print(json.dumps(report, indent=2))
if len(y_tr) != 2934817:
    print(f'[NOTE] train size {len(y_tr):,} differs from the 2,934,817 records of the original split.')
print('E10 training sets written to', DST)
