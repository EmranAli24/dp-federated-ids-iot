"""Build tierC/tierC_run.py from the ORIGINAL robustness notebook (PONE-D-26-52909).

tierC_run.py = build/_head.py (setup, power-cut-safe saving, Tier A bootstrap)
             + NB05 cells 6, 8, 10, 12 VERBATIM, with the asserted edits below
             + build/_tail.py (run loop, lock, log, timing).
Every edit is an exact text replacement that must match once, so any mismatch
with the original code stops the build.

Usage:  python -I build_tierC.py <notebooks_dir> <manifest_csv> <tierC_dir>
"""
import csv, json, sys
from pathlib import Path

NB_DIR, MANIFEST, OUT_DIR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BUILD = Path(__file__).resolve().parent
nb = json.load(open(NB_DIR / '05_robustness.ipynb', encoding='utf-8'))


def cell_src(idx):
    c = nb['cells'][idx]
    assert c['cell_type'] == 'code', (idx, c['cell_type'])
    return ''.join(c['source'])


def edit(src, old, new, count=1):
    n = src.count(old)
    assert n == count, f'expected {count}x, found {n}x: {old[:80]!r}'
    return src.replace(old, new)


c6, c8, c10, c12 = (cell_src(i) for i in (6, 8, 10, 12))
assert c6.startswith('def load_dataset(ds_name):')
assert 'def choose_malicious(n_clients, n_malicious):' in c8
assert c10.startswith('def robustness_metrics(')
assert c12.startswith('def fedavg_aggregate(') and 'def train_robust(' in c12

s = c12
# 1. run tag carries variant and seed
s = edit(s, "    run_tag  = f'rob_{ds_name}_{dp_tag}_{attack_type}_{n_malicious}'\n",
         "    run_tag  = f'rob_{ds_name}_{dp_tag}_{attack_type}_{n_malicious}_{VARIANT}_s{SEED}'\n"
         "    _t_start = time.time()\n")
# 2. attacker fixed to client 0 (decision 21 Dec 2026), not drawn from the seed
s = edit(s, "    malicious   = choose_malicious(n_clients, n_malicious)\n",
         "    malicious   = set(FIXED_ATTACKERS[:n_malicious])   # Tier C: client 0 in every seed\n"
         "    assert len(malicious) == n_malicious and malicious <= {0}, malicious\n")
# 2b. initial weights depend on the seed only (not on runs earlier in the same process),
#     so a restart between runs cannot change them; all 4 runs of a seed share one init
s = edit(s, "    global_model = make_dp_model(input_dim, num_classes).to(DEVICE)\n",
         "    reseed(0, 0)   # Tier C: same initial weights for every run of this seed\n"
         "    global_model = make_dp_model(input_dim, num_classes).to(DEVICE)\n")
# 3. resume: atomic checkpoint with .bak fallback; remember a half-finished round
s = edit(s, "    best_val_f1, best_state, start_round = -1.0, None, 1\n",
         "    best_val_f1, best_state, start_round = -1.0, None, 1\n"
         "    partial = None   # Tier C: clients already finished in an interrupted round\n")
s = edit(s, "    if os.path.exists(resume_path):\n"
            "        ck = torch.load(resume_path, map_location='cpu')\n",
         "    ck = load_ckpt(resume_path)\n"
         "    if ck is not None:\n")
s = edit(s, "        acc_log       = ck.get('accountant_steps', [])\n",
         "        acc_log       = ck.get('accountant_steps', [])\n"
         "        partial       = ck.get('partial')\n")
s = edit(s, "        print(f'  [RESUME] from round {start_round}/{ROB_ROUNDS}')\n",
         "        print(f'  [RESUME] from round {start_round}/{ROB_ROUNDS}'\n"
         "              + (f', clients already done in it: {[p[0] for p in partial[\"clients\"]]}' if partial else '')\n"
         "              + f', accountant entries {len(acc_log)}')\n")
# 4. per-client: skip finished clients of an interrupted round, re-seed, save after each client
s = edit(s, "        client_sds, losses, accs, sizes = [], [], [], []\n"
            "        for c in selected:\n"
            "            sd, l, a, steps = local_train(",
         "        client_sds, losses, accs, sizes = [], [], [], []\n"
         "        done_clients, partial_rows = [], []\n"
         "        if partial is not None and partial['round'] == rnd:\n"
         "            for c0, sd0, l0, a0, n0 in partial['clients']:\n"
         "                client_sds.append(sd0); losses.append(l0); accs.append(a0); sizes.append(n0)\n"
         "                done_clients.append(c0); partial_rows.append((c0, sd0, l0, a0, n0))\n"
         "        partial = None\n"
         "        for c in selected:\n"
         "            if c in done_clients:\n"
         "                continue\n"
         "            reseed(rnd, c)\n"
         "            write_status(state='training', run=run_tag, round=rnd, rounds=ROB_ROUNDS, client=int(c),\n"
         "                         clients_this_round=[int(x) for x in selected])\n"
         "            sd, l, a, steps = local_train(")
s = edit(s, "            client_sds.append(sd); losses.append(l); accs.append(a)\n"
            "            sizes.append(client_sizes[c])\n",
         "            client_sds.append(sd); losses.append(l); accs.append(a)\n"
         "            sizes.append(client_sizes[c])\n"
         "            partial_rows.append((int(c), sd, l, a, client_sizes[c]))\n"
         "            save_ckpt({'round': rnd - 1, 'global_state_dict': global_sd,\n"
         "                       'history': history, 'best_val_f1': best_val_f1,\n"
         "                       'best_state': best_state, 'accountant_steps': acc_log,\n"
         "                       'partial': {'round': rnd, 'clients': partial_rows}},\n"
         "                      resume_path)\n"
         "            print(f'    [saved] round {rnd} client {int(c)} '\n"
         "                  f'({_dt.datetime.now().strftime(\"%H:%M\")}, {(time.time() - t0) / 60:.1f} min into round)')\n")
# 5. end of round: atomic save + status
s = edit(s, "        torch.save({'round': rnd,\n",
         "        save_ckpt({'round': rnd, 'partial': None,\n")
s = edit(s, "                   resume_path)\n\n    global_model.load_state_dict(",
         "                   resume_path)\n"
         "        write_status(state='training', run=run_tag, round=rnd, rounds=ROB_ROUNDS, client=None,\n"
         "                     last_round_minutes=round(el / 60, 1), eta_this_run=str(_dt.timedelta(seconds=int(left * el))),\n"
         "                     val_f1=v_f1)\n\n"
         "    global_model.load_state_dict(")
# 6. results: Tier A-style metrics + predictions, written atomically, metrics.json last
s = edit(s, "    with open(f'{OUT}/{run_tag}_metrics.json', 'w') as f:\n"
            "        json.dump(metrics, f, indent=2)\n",
         "    finish_run(run_tag, metrics, y_test, y_pred, class_names, noise_mult, time.time() - _t_start)\n")
assert 'torch.save(' not in s and 'torch.load(' not in s

body = '\n\n'.join(['# ---- NB05 cell 6 (verbatim)\n' + c6,
                    '# ---- NB05 cell 8 (verbatim; choose_malicious() is no longer called)\n' + c8,
                    '# ---- NB05 cell 10 (verbatim)\n' + c10,
                    '# ---- NB05 cell 12 (asserted edits: see build_tierC.py)\n' + s])
out = (open(BUILD / '_head.py', encoding='utf-8').read() + '\n\n' + body + '\n'
       + open(BUILD / '_tail.py', encoding='utf-8').read())
compile(out, 'tierC_run.py', 'exec')
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / 'tierC_run.py').write_text(out, encoding='utf-8')

# md5 list of everything the run reads (from the Drive copy's manifest)
want = ['config.json', 'lib/fl_ids_lib.py'] + [f'processed/botiot/{f}' for f in
        ('client_0.npz', 'client_1.npz', 'client_2.npz', 'client_3.npz', 'client_4.npz',
         'val_test.npz', 'meta.json')]
rows = {r['path']: r['md5'] for r in csv.DictReader(open(MANIFEST, encoding='utf-8'))}
md5 = {w: rows[w] for w in want}
json.dump(md5, open(OUT_DIR / 'expected_md5.json', 'w'), indent=2)
print(f'built {OUT_DIR / "tierC_run.py"} ({len(out.splitlines())} lines), expected_md5.json ({len(md5)} files)')
