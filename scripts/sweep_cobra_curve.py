#!/usr/bin/env python3
"""Trace the performance/error curve COBRA's own tuner can reach.

For each graph we sweep the error-threshold argument of `cobra_tune` across its
whole meaningful range, run whatever configuration the tuner emits, and record
the measured (rmse, runtime). The result is COBRA's achievable curve, directly
comparable to the exhaustive Pareto frontier from run_pareto.sh.

Choosing the thresholds
-----------------------
Algorithm 2 binary-searches the largest accumulation count n with
    err(n) = (n-1) * 2^-11 <= threshold          (fp16)
and emits that n as `degree_threshold`. The map threshold -> n is monotone and
saturates at the graph's maximum row degree, so a fixed list of thresholds would
land on wildly different numbers of distinct configs from graph to graph
(Pubmed's max degree is 172, LiveJournal's is ~15k). Instead we invert the
model: pick a log-spaced ladder of n in [1, maxAggrs] -- read per graph from the
tuner itself -- and feed back the threshold (n-1)*2^-11 that selects it. Every
graph therefore gets the same *shape* of sweep over its own dynamic range.

The two extremes are always included:
    threshold 0    -> n = 1        most precise (every row accumulates in fp32)
    threshold inf  -> n = maxAggrs most performant (16-bit accumulation, and the
                                   A16 build if the TC accumulator can be 16-bit)

Duplicate configurations (different thresholds selecting the same n) are run once.

Output: $OUT_DIR/cobra_curve/cobra_curve[_bf16].csv, written incrementally.
"""
import argparse, csv, os, re, subprocess, time

import paths

TUNE = os.path.join(paths.BUILD_DIR, 'cobra_tune')
CALIB = paths.COBRA_CALIB
ITERS = 100
OUTDIR = os.path.join(paths.OUT_DIR, 'cobra_curve')
OUT = os.path.join(OUTDIR, 'cobra_curve.csv')

# graph -> (original dir, Louvain-reordered dir)
GRAPHS = [(name, paths.orig_dir(d), paths.reord_dir(d)) for name, d in paths.GRAPHS]

# unit roundoff per accumulation: fp16 has a 10-bit mantissa, bf16 a 7-bit one,
# so the same threshold selects a much smaller n under bf16 and each graph's
# ladder still has to be inverted through the precision actually being tuned.
EPS = {'fp16': 2.0 ** -11, 'bf16': 2.0 ** -8}
# log-spaced accumulation counts; clipped to each graph's max row degree
N_LADDER = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
            384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
            16384, 24576, 32768]

FIELDS = ['graph', 'threshold', 'target_n', 'exe', 'matrix_dir', 'reorder',
          'cols_per_tile', 'degree_threshold', 'block_density', 'block_skip',
          'allow_tc', 'tc_acc', 'max_aggrs', 'tune_s', 'pre', 'rmse',
          'time_ms', 'std_ms']


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_tuner(orig, reord, thr, prec='fp16'):
    """-> dict with the tuner's decisions and the emitted run command."""
    cmd = [TUNE, orig, str(thr), '--reordered', reord, '--calib', CALIB,
           '--iters', str(ITERS), '--prec', prec]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if p.returncode != 0:
        log(f"  tuner failed ({p.returncode}): {p.stderr.strip()[:200]}")
        return None
    out = p.stdout

    def grab(pat, cast=str, default=None):
        m = re.search(pat, out)
        return cast(m.group(1)) if m else default

    # the emitted run command: ./<exe> \  <dir> \ <iters> \ <cols> \ <degt> \ <dens> \ <skip>
    m = re.search(r'Run command:\s*\n\s*\./(\S+)\s*\\\s*\n\s*(\S+)\s*\\\s*\n'
                  r'\s*(\d+)\s*\\\s*\n\s*(\d+)\s*\\\s*\n\s*(\d+)\s*\\\s*\n'
                  r'\s*(\d+)\s*\\\s*\n\s*(\d+)', out)
    if not m:
        log("  could not parse the run command from the tuner output")
        return None
    exe, mdir, _it, cols, degt, dens, skip = m.groups()
    return {
        'exe': exe, 'matrix_dir': mdir, 'cols_per_tile': cols,
        'degree_threshold': degt, 'block_density': dens, 'block_skip': skip,
        'reorder': grab(r'reordering \(x_z1\)\s*:\s*(\S+)'),
        'allow_tc': grab(r'allow TCs \(a_TC\)\s*:\s*(\S+)'),
        'tc_acc': grab(r'TC acc type \(x_k1\)\s*:\s*(\S+)'),
        'max_aggrs': grab(r'max aggregations\s*:\s*(\d+)', int),
        'tune_s': grab(r'tuning time \(s\)\s*:\s*([\d.e+-]+)', float),
    }


def run_config(cfg):
    """Run the emitted executable -> (pre, rmse, time_ms, std_ms)."""
    exe = os.path.join(paths.BUILD_DIR, cfg['exe'])
    if not os.path.exists(exe):
        log(f"  missing executable {exe}")
        return None
    cmd = [exe, cfg['matrix_dir'], str(ITERS), cfg['cols_per_tile'],
           cfg['degree_threshold'], cfg['block_density'], cfg['block_skip']]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if p.returncode != 0:
        log(f"  run failed ({p.returncode}): {p.stderr.strip()[:200]}")
        return None
    vals = p.stdout.strip().split(',')
    if len(vals) < 4:
        log(f"  unexpected output: {p.stdout.strip()[:120]}")
        return None
    return vals[:4]


def load_done():
    """Configs already measured, so a restart resumes instead of redoing work."""
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            for r in csv.DictReader(fh):
                done.add((r['graph'], r['exe'], r['matrix_dir'],
                          r['cols_per_tile'], r['degree_threshold'],
                          r['block_density'], r['block_skip']))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('graphs', nargs='*', help='restrict to these graphs')
    ap.add_argument('--prec', choices=['fp16', 'bf16'], default='fp16',
                    help='input precision to tune for (default: fp16)')
    ap.add_argument('--out', help='output CSV (default: cobra_curve[_<prec>].csv)')
    args = ap.parse_args()
    only = args.graphs
    prec = args.prec
    eps = EPS[prec]
    global OUT
    OUT = args.out or os.path.join(
        OUTDIR, 'cobra_curve.csv' if prec == 'fp16' else f'cobra_curve_{prec}.csv')
    os.makedirs(OUTDIR, exist_ok=True)
    done = load_done()
    if done:
        log(f"resuming: {len(done)} configs already measured")
    new = not os.path.exists(OUT)
    fh = open(OUT, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
        fh.flush()

    for name, orig, reord in GRAPHS:
        if only and name not in only:
            continue
        log(f"=== {name} ===")
        base = run_tuner(orig, reord, 'inf', prec)
        if not base:
            continue
        maxa = base['max_aggrs']
        log(f"  max aggregations = {maxa}, reorder = {base['reorder']}, "
            f"TC = {base['allow_tc']}, prec = {prec}")

        # threshold ladder: 0 (most precise), the n-ladder up to maxAggrs, inf
        targets = [n for n in N_LADDER if n <= maxa]
        if maxa not in targets:
            targets.append(maxa)
        thrs = [('0', 1)] + [(repr((n - 1) * eps), n) for n in targets if n > 1]
        thrs.append(('inf', maxa))

        seen = {}
        for thr, tgt in thrs:
            cfg = run_tuner(orig, reord, thr, prec)
            if not cfg:
                continue
            key = (cfg['exe'], cfg['matrix_dir'], cfg['cols_per_tile'],
                   cfg['degree_threshold'], cfg['block_density'], cfg['block_skip'])
            if (name,) + key in done:
                seen[key] = thr
                continue
            if key in seen:
                log(f"  thr={thr} -> degt={cfg['degree_threshold']} "
                    f"(duplicate of thr={seen[key]}, skipped)")
                continue
            seen[key] = thr
            t0 = time.time()
            res = run_config(cfg)
            if not res:
                continue
            pre, rmse, tms, std = res
            row = dict(cfg)
            row.update({'graph': name, 'threshold': thr, 'target_n': tgt,
                        'pre': pre, 'rmse': rmse, 'time_ms': tms, 'std_ms': std})
            w.writerow(row)
            fh.flush()
            log(f"  thr={thr:<24} degt={cfg['degree_threshold']:<6} "
                f"{cfg['exe']:<20} rmse={float(rmse):.6g} time={float(tms):.4f} ms "
                f"({time.time()-t0:.0f}s)")
    fh.close()
    log("done")


if __name__ == '__main__':
    main()
