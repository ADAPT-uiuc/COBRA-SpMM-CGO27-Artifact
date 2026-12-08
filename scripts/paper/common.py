"""Shared loaders for the scripts that turn result CSVs into the paper's figures and tables.

A results directory holds one GPU's runs, one sub-directory per system and image:

    <results>/spmm/cobra/cobra_eval_tuned.csv    run_spmm.sh     (cobra image)
    <results>/spmm/cobra/cusparse_eval.csv       run_cusparse.sh (cobra image): ALG2/ALG3 on the
                                                 CSR as is (a2, a3) and after
                                                 cusparseSpMM_preprocess (a2_pre, a3_pre)
    <results>/spmm/sspmm/sspmm.csv               sspmm image
    <results>/spmm/flashsparse/flashsparse.csv   flashsparse image (SpMM mode)
    <results>/spmm/sparsetir/sparsetir.csv       sparsetir image
    <results>/gnn/...                            run_gnn.sh and the GNN baselines

Every SpMM CSV uses the schema graph,preci,algo,pre,err,time,std (time in ms, err = RMSE
against the fp32 result).
"""
import csv, math, os

# Graph order and labels of Fig. 7 (PM, RD, OA, OP, MC, CA, PA, CL).
FIG_GRAPHS = ['Pubmed', 'Reddit', 'Arxiv', 'Products', 'Myciel17', 'Amazon', 'Packing',
              'LiveJournal']

# The FlashSparse kernel the paper reports (8x1 blocks with the row mapping).
FLASHSPARSE_ALGO = 'fs_8_1_map'

# The SSpMM kernel the paper reports. sspmm.csv also holds TSpMM ('tspmm'), SSpMM's dense
# TC kernel; the paper's RMSE values are those of 'sspmm'.
SSPMM_ALGO = 'sspmm'

# COBRA's three tuned points, named as in Table 6: (i) most precise, (ii) balanced,
# (iii) fastest.
TARGETS = [('i', 'high'), ('ii', 'bal'), ('iii', 'low')]


def read_csv(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _index(rows, algo=None):
    """{(graph, preci): (time_ms, rmse)} for one algorithm."""
    out = {}
    for r in rows or []:
        if algo is None or r['algo'] == algo:
            out[(r['graph'], r['preci'])] = (float(r['time']), float(r['err']))
    return out


# Baseline points the paper leaves out (Sec. 6.3, "anomalously high runtimes"):
# {(gpu, baseline): {(graph, preci), ...}}. On the A100, cuSPARSE ALG2 bf16 takes about
# 1.1-1.4 s per iteration on Reddit and Myciel17 (every iteration, not a single stall; ALG3
# takes 23 ms), with or without cusparseSpMM_preprocess, so Fig. 7 (26) and (29) and
# Table 6 omit those two points.
OMITTED = {('A100', 'CuSparse-A2'): {('Reddit', 'bf16'), ('Myciel17', 'bf16')},
           ('A100', 'CuSparse-A2-Pre'): {('Reddit', 'bf16'), ('Myciel17', 'bf16')}}


# Where each system's CSV is: in a results directory (RUN) and in expected/<gpu>/ (EXPECTED,
# our testbed's rows, one flat directory).
RUN = {'cobra': 'spmm/cobra/cobra_eval_tuned.csv', 'cusparse': 'spmm/cobra/cusparse_eval.csv',
       'SSpMM': 'spmm/sspmm/sspmm.csv', 'FlashSparse': 'spmm/flashsparse/flashsparse.csv',
       'SparseTIR': 'spmm/sparsetir/sparsetir.csv'}
EXPECTED = {k: os.path.basename(v) for k, v in RUN.items()}


def load_spmm(res_dir, gpu=None, layout=RUN):
    """All SpMM results of one GPU (gpu = 'H100' or 'A100' applies OMITTED).

    Returns {'cobra': {(graph, preci): {'high'|'bal'|'low': (time, rmse)}},
             'baselines': {name: {(graph, preci): (time, rmse)}}}; a system whose CSV is
    missing is left out, and the callers skip it.
    """
    cobra_rows = read_csv(os.path.join(res_dir, layout['cobra']))
    if cobra_rows is None:
        raise SystemExit(f"missing {os.path.join(res_dir, layout['cobra'])} (run_spmm.sh)")
    cobra = {}
    for r in cobra_rows:
        cobra.setdefault((r['graph'], r['preci']), {})[r['algo']] = (float(r['time']),
                                                                    float(r['err']))
    # make_cobra_eval_tuned.py emits only 'high' when the tuner's whole curve is one plan
    # (Myciel17 bf16), and omits 'bal' when no distinct middle point exists. The missing
    # targets then are that same plan.
    for pts in cobra.values():
        pts.setdefault('low', pts['high'])
        pts.setdefault('bal', pts['low'] if pts['low'] != pts['high'] else pts['high'])

    base = {}
    cus = read_csv(os.path.join(res_dir, layout['cusparse']))
    if cus is not None:
        for name, algo in [('CuSparse-A2', 'a2'), ('CuSparse-A3', 'a3'),
                           ('CuSparse-A2-Pre', 'a2_pre'), ('CuSparse-A3-Pre', 'a3_pre')]:
            pts = _index(cus, algo)
            if pts:
                base[name] = pts
    for name, algo in [('SSpMM', SSPMM_ALGO), ('FlashSparse', FLASHSPARSE_ALGO),
                       ('SparseTIR', None)]:
        rows = read_csv(os.path.join(res_dir, layout[name]))
        if rows is not None:
            base[name] = _index(rows, algo)
    for (g, name), pts in OMITTED.items():
        if g == gpu and name in base:
            for k in pts:
                if base[name].pop(k, None) is not None:
                    print(f"  {gpu}: omitting {name} {k[0]} {k[1]} (as in the paper)")
    return {'cobra': cobra, 'baselines': base}


def gmean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float('nan')
