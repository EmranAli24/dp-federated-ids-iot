"""Power-cut test for tierC_run.py: abrupt kills (TerminateProcess) at many points,
one corrupted checkpoint, then compare with an uninterrupted run on the same fake data."""
import json, os, subprocess, sys, tempfile, time, glob
from pathlib import Path
import numpy as np

PY, RUN, REAL = sys.argv[1], sys.argv[2], sys.argv[3]
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')


def fake_root():
    d = tempfile.mkdtemp(prefix='tierC_kt_')
    subprocess.run([PY, RUN, '--root', REAL, '--make-fake-root', d], check=True, env=env)
    return d


def run(root, kill_on=None, delay=0.0):
    p = subprocess.Popen([PY, RUN, '--root', root, '--variant', 'smoke', '--seed', '44'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         encoding='utf-8')
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        if kill_on and kill_on in line:
            time.sleep(delay)
            p.kill(); p.wait()
            return 'killed', lines
    p.wait()
    return p.returncode, lines


A = fake_root(); rc, _ = run(A); assert rc == 0, rc
B = fake_root()
schedule = [  # (text that triggers the kill, extra seconds before the kill)
    ('[saved] round 2 client', 0.0),                    # run 1, just after a mid-round save
    ('R  1/3', 0.05),                                   # run 1 resumed: right after a round
    ('[poison] client 0', 0.3),                         # run 2 (label flip): mid local training
    ('[DP] effective', 0.2),                            # run 3 (DP flip): inside first client
    ('[saved] round 2 client', 0.0),                    # run 3: mid-round, then CORRUPT newest ckpt
    ('[saved] round 3 client', 0.0),                    # run 3: last round
    ('rob_botiot_dpon_none_0', 0.0),                    # run 4 starts
]
events = []
for i, (trig, d) in enumerate(schedule):
    rc, lines = run(B, trig, d)
    resumes = [l for l in lines if '[RESUME]' in l or '[SKIP]' in l]
    events.append((trig, rc, resumes))
    if i == 4:  # corrupt the newest checkpoint of the active run (power cut mid-write)
        ck = sorted(glob.glob(f'{B}/checkpoints/tierC/*_checkpoint.pt'), key=os.path.getmtime)[-1]
        with open(ck, 'r+b') as f:
            f.truncate(os.path.getsize(ck) // 3)
        events.append(('CORRUPTED ' + os.path.basename(ck), None, []))
rc, lines = run(B)
events.append(('final', rc, [l for l in lines if '[RESUME]' in l or '[SKIP]' in l or 'using' in l]))
for e in events:
    print(e[0], '->', e[1]); [print('     ', r) for r in e[2]]

ok = True
for mA in sorted(glob.glob(f'{A}/outputs/revision_tierC/*_metrics.json')):
    mB = mA.replace(A, B)
    a, b = json.load(open(mA)), json.load(open(mB))
    same = all(a[k] == b[k] for k in ('epsilon', 'num_rounds', 'confusion_matrix', 'noise_multiplier')) \
        and a['test'] == b['test'] and a['val'] == b['val']
    pa = np.load(mA.replace('_metrics.json', '_preds.npz'))['y_pred']
    pb = np.load(mB.replace('_metrics.json', '_preds.npz'))['y_pred']
    same = same and np.array_equal(pa, pb)
    ok &= same
    print(f'{os.path.basename(mA):55s} identical={same}  acc={b["test"]["accuracy"]:.4f} eps={b["epsilon"]}')
# accountant: number of DP steps recorded must equal the uninterrupted run
import torch
for cA in sorted(glob.glob(f'{A}/checkpoints/tierC/*dpon*_checkpoint.pt')):
    sa = torch.load(cA, weights_only=True)['accountant_steps']
    sb = torch.load(cA.replace(A, B), weights_only=True)['accountant_steps']
    n = lambda s: sum(e['num_steps'] for e in s)
    print(f'{os.path.basename(cA):55s} accountant steps A={n(sa)} B={n(sb)} entries A={len(sa)} B={len(sb)}')
    ok &= sa == sb
print('KILL-TEST:', 'PASSED' if ok else 'FAILED')
