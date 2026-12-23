

# ====================================================================== Tier C main
class _Tee:
    """Everything printed also goes to the log file (the scheduled task has no console)."""
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        for t in (self.stream, self.fh):
            if t is not None:
                try:
                    t.write(s); t.flush()
                except Exception:
                    pass

    def flush(self):
        pass


def _start_log(name):
    fh = open(f'{LOGS}/{name}.log', 'a', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)
    print(f'\n######## {_dt.datetime.now().isoformat(timespec="seconds")}  pid {os.getpid()}  '
          f'{" ".join(sys.argv[1:])}')


def _take_lock(name):
    """One process per (variant, seed). The OS frees the lock when the process dies,
    including after a power cut, so a stale lock can never block a restart."""
    fh = open(f'{LOGS}/{name}.lock', 'a+')
    try:
        if os.name == 'nt':
            import msvcrt
            fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    return fh


def run_tag_of(attack_type, n_malicious, use_dp):
    return f'rob_botiot_{"dpon" if use_dp else "dpoff"}_{attack_type}_{n_malicious}_{VARIANT}_s{SEED}'


def steps_per_run(variant, seed, n_malicious, sizes, bs):
    """Exact client sequence of a run (selection depends only on seed and round)."""
    rounds, epochs = VARIANTS[variant]
    mal = set(FIXED_ATTACKERS[:n_malicious])
    k = max(1, int(CONFIG['FRACTION_FIT'] * len(sizes)))
    steps = 0
    for rnd in range(1, rounds + 1):
        rng = np.random.default_rng(seed * 1000 + rnd)
        for c in select_round_clients(len(sizes), k, mal, rng):
            steps += epochs * math.ceil(sizes[c] / bs)
    return steps, rounds


def timing():
    X_clients, y_clients, X_val, y_val, X_test, y_test, meta = load_dataset('botiot')
    sizes = [len(y) for y in y_clients]
    ds_t = TensorDataset(torch.from_numpy(X_clients[0]).float(), torch.from_numpy(y_clients[0]).long())
    res = {}
    for use_dp in (False, True):
        n = args.timing_steps if use_dp else 3 * args.timing_steps
        model = make_dp_model(meta['input_dim'], meta['num_classes']).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=CONFIG['LEARNING_RATE'])
        loader = DataLoader(ds_t, batch_size=ROB_BS, shuffle=True)
        if use_dp:
            model, opt, loader = PrivacyEngine(accountant='rdp').make_private(
                module=model, optimizer=opt, data_loader=loader,
                noise_multiplier=1.4746, max_grad_norm=CONFIG['MAX_GRAD_NORM'])
        crit = nn.CrossEntropyLoss(); model.train()
        it, done, t0 = iter(loader), 0, None
        while done < n + 20:
            try:
                X_b, y_b = next(it)
            except StopIteration:
                it = iter(loader); X_b, y_b = next(it)
            if done == 20:                       # 20 warm-up steps are not timed
                if DEVICE.type == 'cuda': torch.cuda.synchronize()
                t0 = time.time()
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            opt.zero_grad(); loss = crit(model(X_b), y_b); loss.backward(); opt.step()
            loss.item(); done += 1
        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        res[use_dp] = (time.time() - t0) / n
        print(f'TIMING: {"DP on " if use_dp else "DP off"}  {res[use_dp] * 1000:.1f} ms/step '
              f'({n} steps, batch {ROB_BS}, {VERSIONS["gpu"]})')
        del model, opt, loader; gc.collect()
    model = make_dp_model(meta['input_dim'], meta['num_classes']).to(DEVICE).eval()
    t0 = time.time()
    with torch.no_grad():
        Xv = torch.from_numpy(X_val).float()
        for i in range(0, len(Xv), EVAL_BS):
            model(Xv[i:i + EVAL_BS].to(DEVICE)).argmax(1).cpu()
    ev = time.time() - t0
    print(f'TIMING: validation pass {ev:.1f} s ({len(X_val):,} rows)')
    for variant, seeds in (('full', (43, 44)), ('lite', (42, 43, 44))):
        tot = 0.0
        for seed in seeds:
            for atk, n_mal, dp in TIERC_RUNS:
                st, rounds = steps_per_run(variant, seed, n_mal, sizes, ROB_BS)
                tot += st * res[dp] + rounds * 2 * ev     # val pass each round + final evals
        print(f'PROJECT: C-{variant}: {len(seeds) * len(TIERC_RUNS)} runs, about {tot / 3600:.1f} h '
              f'in ONE process (seeds {", ".join(map(str, seeds))})')


def main():
    name = f'tierC_{VARIANT}_s{SEED}'
    lock = _take_lock(name)
    if lock is None:
        print(f'[LOCK] another process is already running {name}: exiting.')
        sys.exit(3)
    _start_log(name)
    print(f'[SETUP] versions: {json.dumps(VERSIONS)}')
    if VARIANT != 'smoke' and DEVICE.type != 'cuda':
        print('[ERROR] no CUDA GPU visible: refusing to train on the CPU (the worker retries later).')
        sys.exit(4)
    save_json(VERSIONS, f'{OUT}/versions_{VARIANT}_s{SEED}.json')
    for atk, n_mal, dp in TIERC_RUNS:
        tag = run_tag_of(atk, n_mal, dp)
        if os.path.exists(f'{OUT}/{tag}_metrics.json'):
            print(f'[SKIP] {tag}: already finished')
            continue
        train_robust('botiot', atk, n_mal, dp)
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    write_status(state='ALL DONE')
    print(f'[DONE] all {len(TIERC_RUNS)} runs of {VARIANT} seed {SEED} are finished.')


if args.timing:
    _start_log('timing')   # logs/tierC/timing.log, returned by pack_results.py
    timing()
else:
    main()
