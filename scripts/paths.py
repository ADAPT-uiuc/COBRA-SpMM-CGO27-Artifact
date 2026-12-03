"""Locations shared by the artifact's scripts. Every value can be overridden by the
environment variable of the same name; the defaults are the paths inside the `cobra` image.

DATA_DIR    original matrices, one directory per graph (Adj_src.npy, Adj_dst.npy, ...)
REORD_DIR   the same graphs after Louvain reordering (reorder_native)
GPU_TAG     h100nvl or a100: selects configs/<tag>/ and expected/<tag>/
BUILD_DIR   the CMake build directory holding the COBRA executables
COBRA_CALIB calibration file the tuner reads
OUT_DIR     where results are written
COBRA_GRAPHS  the graphs to run (default: the paper's 8), space-separated; each entry is a
            paper label (Reddit) or the directory name of another matrix, which is then also its
            label (the baselines label their results the same way)
"""
import os

DATA_DIR = os.environ.get('DATA_DIR', '/data')
REORD_DIR = os.environ.get('REORD_DIR', os.path.join(DATA_DIR, 'louvain'))
GPU_TAG = os.environ.get('GPU_TAG', 'h100nvl')
BUILD_DIR = os.environ.get('BUILD_DIR', '/opt/cobra/build')
COBRA_CALIB = os.environ.get('COBRA_CALIB', f'/opt/cobra/configs/{GPU_TAG}/cobra_calib.conf')
OUT_DIR = os.environ.get('OUT_DIR', '/results')

# The 8 evaluation graphs (paper label -> dataset directory name), in the paper's order.
PAPER_GRAPHS = [
    ('Pubmed', 'PubmedGraphDataset'),
    ('Myciel17', 'mycielskian17'),
    ('Arxiv', 'ogbn-arxiv'),
    ('Reddit', 'RedditDataset'),
    ('Amazon', 'com-Amazon'),
    ('Packing', 'packing-500x100x100-b050'),
    ('Products', 'ogbn-products'),
    ('LiveJournal', 'com-LiveJournal'),
]


def _parse(spec):
    known = dict(PAPER_GRAPHS)
    graphs = []
    for entry in spec.split():
        graphs.append((entry, known.get(entry, entry)))
    return graphs


GRAPHS = _parse(os.environ['COBRA_GRAPHS']) if os.environ.get('COBRA_GRAPHS') else PAPER_GRAPHS


def orig_dir(dset):
    return os.path.join(DATA_DIR, dset) + '/'


def reord_dir(dset):
    return os.path.join(REORD_DIR, dset) + '/'
