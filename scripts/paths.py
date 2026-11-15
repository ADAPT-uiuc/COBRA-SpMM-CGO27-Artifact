"""Locations shared by the artifact's scripts. Every value can be overridden by the
environment variable of the same name; the defaults are the paths inside the `cobra` image.

DATA_DIR    original matrices, one directory per graph (Adj_src.npy, Adj_dst.npy, ...)
REORD_DIR   the same graphs after Louvain reordering (reorder_native): louvain/ on the
            H100, louvain_a100/ on the A100
GPU_TAG     h100nvl or a100: selects configs/<tag>/ and expected/<tag>/
BUILD_DIR   the CMake build directory holding the COBRA executables
COBRA_CALIB calibration file the tuner reads
OUT_DIR     where results are written
"""
import os

DATA_DIR = os.environ.get('DATA_DIR', '/data')
GPU_TAG = os.environ.get('GPU_TAG', 'h100nvl')
# louvain_a100/: the A100's orderings (only Products differs; the rest link to louvain/).
REORD_DIR = os.environ.get('REORD_DIR', os.path.join(
    DATA_DIR, 'louvain_a100' if GPU_TAG == 'a100' else 'louvain'))
BUILD_DIR = os.environ.get('BUILD_DIR', '/opt/cobra/build')
COBRA_CALIB = os.environ.get('COBRA_CALIB', f'/opt/cobra/configs/{GPU_TAG}/cobra_calib.conf')
OUT_DIR = os.environ.get('OUT_DIR', '/results')

# The 8 evaluation graphs (paper label -> dataset directory name), in the paper's order.
GRAPHS = [
    ('Pubmed', 'PubmedGraphDataset'),
    ('Myciel17', 'mycielskian17'),
    ('Arxiv', 'ogbn-arxiv'),
    ('Reddit', 'RedditDataset'),
    ('Amazon', 'com-Amazon'),
    ('Packing', 'packing-500x100x100-b050'),
    ('Products', 'ogbn-products'),
    ('LiveJournal', 'com-LiveJournal'),
]


def orig_dir(dset):
    return os.path.join(DATA_DIR, dset) + '/'


def reord_dir(dset):
    return os.path.join(REORD_DIR, dset) + '/'
