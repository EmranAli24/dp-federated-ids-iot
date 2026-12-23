# Tier C runbook: RTX 3060 PC (Windows)

Same steps as the PDF `TierC_Guide_3060_PC.pdf`.

**What runs:** 20% label flipping (client 0 relabels its attack rows as Normal) with DP off and on, plus the clean controls, on BoT-IoT, over new seeds.
- 4 runs per seed: DP off clean → DP off flip → DP on flip → DP on clean.
- **C-full** = the paper's setting (30 rounds × 5 local epochs), seeds 43 and 44.
- **C-lite** = 15 × 2, seeds 42, 43 and 44.
- Which one is decided after the timing test (step 7).

**Power cuts are expected and safe.** The run saves after every client. When the power comes back, the PC switches on (step 2) and the task restarts the run where it stopped (step 8). At most one client's training is repeated, and the result is the same as without the cut: this was tested.

Folder used below: `C:\TierC`. Any drive works if it has **15 GB free**.

## 1. Copy the package and the data
1. Unzip `tierC_package.zip` to `C:\TierC`. You should then have `C:\TierC\CLAUDE.md`, `C:\TierC\config.json`, `C:\TierC\lib\` and `C:\TierC\tierC\`.
2. In Google Drive, open `My Drive/IDS_Research_revision/processed/botiot` and download these 7 files (about 470 MB). Unzip them if Drive zips them.
   - `client_0.npz` … `client_4.npz`
   - `val_test.npz`
   - `meta.json`
3. Put the 7 files into `C:\TierC\processed\botiot\`.

## 2. BIOS: switch on after a power cut (once)
1. Restart the PC and press **Del** or **F2** while it starts.
2. Find **"Restore on AC Power Loss"**. It is often under *Advanced → APM* or *Power*. Other names are "AC Back", "Power On after Power Failure" and "State after G3".
3. Set it to **Power On**, then save and exit (usually F10).

## 3. Windows (once)
- **Settings → Windows Update → Pause updates**, for the longest period offered.
- Plug the PC directly into the wall socket, with free airflow around the case.
- If Python 3.10–3.13 is missing, install **Python 3.12** from python.org and tick "Add python.exe to PATH".

## 4. Open Claude Code in C:\TierC
Open a terminal in `C:\TierC`, start Claude Code (your other account) and paste:
> Read CLAUDE.md and tierC\RUNBOOK_TierC_local.md. Create RETURN\CLAUDE_RETURN.md from the template. Then guide me step by step from step 5, one step at a time, and update the handoff file after each step.

## 5. Setup (no admin, about 10–20 min, downloads about 3 GB)
```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\TierC\tierC\setup_pc.ps1
```
Expected at the end:
- `[SETUP] opacus 1.6.0 | torch … | gpu NVIDIA GeForce RTX 3060`
- `CHECK-FILES: 9/9 OK`
- `SETUP DONE`

## 6. Smoke test (about 2 min)
```
cd C:\TierC
venv\Scripts\python.exe tierC\tierC_run.py --smoke
```
Expected: `SMOKE: PASSED`.

## 7. Timing test (about 15 min), then the decision
Run nothing else on the GPU during this test.
```
cd C:\TierC
venv\Scripts\python.exe tierC\tierC_run.py --timing
venv\Scripts\python.exe tierC\tierC_run.py --timing-parallel 2
venv\Scripts\python.exe tierC\pack_results.py --interim
```
1. **Bring the `RETURN\TierC_results_…_interim.zip` to the laptop.** It holds the timing, setup and handoff.
2. Claude on the laptop gives the finish dates for C-full and C-lite, with 1 or 2 workers.
3. You decide, and get one command line for step 8.

## 8. Start the runs (admin, after the decision)
1. Open **PowerShell as administrator** from your own Windows account.
2. Run the lines from the laptop. For example, C-full with two workers in parallel:
   ```
   cd C:\TierC\tierC
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
   .\admin_setup.ps1 -Variant full -Workers "43","44" -Start
   ```
   `Set-ExecutionPolicy -Scope Process` only affects that one window.
This does three things:
- It sets the power plan to never sleep on mains and switches hibernation off.
- It creates one task per worker. The task runs under your own account with normal rights (no password is stored) and starts at every boot, even before login. `-Start` starts it now.
- The script prints `Tasks will run as: …`, which must be your account.

## 9. Power-cut drill (once, about 20 min)
1. Wait for the first save: the line `[saved] round 1 client …` in `C:\TierC\logs\tierC\tierC_<variant>_s<seed>.log`.
2. **Switch the PC off at the wall** for 10 seconds, then switch it on again.
3. Do not log in. Wait 5 minutes.
4. Log in and run the status (step 10). Expected:
   - `RUNNING … round 1/…`;
   - a new `worker started` line in `worker.log`;
   - `[RESUME] … clients already done in it: [0]` in the run log.

## 10. Every day: status
```
C:\TierC\venv\Scripts\python.exe C:\TierC\tierC\tierC_status.py
```
Ask Claude Code to add the status to the handoff file. Tell the laptop if anything looks wrong: a warning about an old heartbeat, errors, or a hot GPU.

## 11. When everything is finished
The status shows 4 × DONE per seed, and `worker.log` says `worker finished all its seeds`.
1. Claude Code updates `RETURN\CLAUDE_RETURN.md` for the last time.
2. Run:
   ```
   C:\TierC\venv\Scripts\python.exe C:\TierC\tierC\pack_results.py
   ```
3. Bring `RETURN\TierC_results_<date>_<time>.zip` to the laptop. It holds the results, logs, checkpoints, the handoff and an md5 manifest.

## If you must stop
Stopping is safe at any time. Run it in PowerShell as administrator:
```
cd C:\TierC\tierC
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\stop_tierC.ps1             # stop now; the runs start again at the next boot
.\stop_tierC.ps1 -Disable    # stop now and do not start at boot
.\stop_tierC.ps1 -Enable     # allow the start at boot again (then restart the PC)
```

## Do not
- Edit any file in `C:\TierC\tierC\`.
- Delete anything in `checkpoints`, `outputs`, `logs` or `RETURN`.
- Start `tierC_run.py --variant …` by hand.
- Run anything else on the GPU during the runs.
