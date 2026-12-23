"""Tier C status: paste the whole output to Claude (on the laptop) once a day.

    venv\\Scripts\\python.exe tierC\\tierC_status.py
Standard library only, read-only.
"""
import datetime as dt, glob, json, os, shutil, subprocess
from pathlib import Path
import sys
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
LOGS, OUT = ROOT / 'logs/tierC', ROOT / 'outputs/revision_tierC'
RUNS = ['dpoff_none_0', 'dpoff_label_flip_1', 'dpon_label_flip_1', 'dpon_none_0']
now = dt.datetime.now()
print(f'TIER C STATUS  {now.isoformat(timespec="minutes")}  ({ROOT})')


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f'({type(e).__name__})'


statuses = sorted(LOGS.glob('status_*.json'))
if not statuses:
    print('No run has started yet.')
for sp in statuses:
    st = json.load(open(sp, encoding='utf-8'))
    v, s = st.get('variant'), st.get('seed')
    if v == 'smoke':
        continue
    age = (now - dt.datetime.fromisoformat(st['heartbeat'])).total_seconds() / 60
    print(f'\n== C-{v} seed {s}: last heartbeat {age:.0f} min ago'
          + ('   <-- OLD: is the PC on and the task running?' if age > 150 and st.get('state') != 'ALL DONE' else ''))
    for r in RUNS:
        tag = f'rob_botiot_{r}_{v}_s{s}'
        m = OUT / f'{tag}_metrics.json'
        if m.exists():
            j = json.load(open(m, encoding='utf-8'))
            t = j['test']
            lo, hi = j['bootstrap']['macro_f1_ci']
            eps = f"  eps {j['epsilon']:.3f}" if j.get('epsilon') is not None else ''
            print(f'  DONE     {r:20s} acc {100 * t["accuracy"]:6.2f}  macro-F1 {100 * t["macro_f1"]:6.2f} '
                  f'[{100 * lo:.2f}, {100 * hi:.2f}]{eps}')
        elif st.get('run') == tag:
            cl = st.get('client')
            where = f'round {st["round"]}/{st["rounds"]}' + (f', training client {cl}' if cl is not None else ', round finished')
            extra = ''
            if st.get('last_round_minutes'):
                extra = f'  (last round {st["last_round_minutes"]} min, ETA this run {st.get("eta_this_run")})'
            print(f'  RUNNING  {r:20s} {where}{extra}')
        else:
            print(f'  waiting  {r}')

wl = LOGS / 'worker.log'
if wl.exists():
    print('\n-- worker.log (last 6 lines)')
    print('\n'.join(wl.read_text(encoding='utf-8', errors='replace').splitlines()[-6:]))
for lg in sorted(LOGS.glob('tierC_*_s*.log')):
    if '_smoke_' in lg.name:
        continue
    lines = lg.read_text(encoding='utf-8', errors='replace').splitlines()
    errs = [l for l in lines if 'Error' in l or 'Traceback' in l or '[WARN]' in l]
    print(f'\n-- {lg.name}: last 3 lines' + (f'  ({len(errs)} error/warning lines in total)' if errs else ''))
    print('\n'.join(lines[-3:]))
    if errs:
        print('   last error/warning: ' + errs[-1])

print('\n-- GPU')
print(sh(['nvidia-smi', '--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw',
          '--format=csv,noheader']))
du = shutil.disk_usage(ROOT)
print(f'-- disk: {du.free / 2**30:.1f} GB free')
print('-- tasks')
print(sh(['powershell', '-NoProfile', '-Command',
          "Get-ScheduledTask -TaskName 'TierC_*' -ErrorAction SilentlyContinue | ForEach-Object { $_.TaskName + '  ' + $_.State }"]) or '(none registered)')
up = sh(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString("s")'])
print(f'-- last boot: {up}')
