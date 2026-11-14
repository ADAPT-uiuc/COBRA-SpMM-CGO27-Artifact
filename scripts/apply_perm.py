#!/usr/bin/env python3
"""Permute node-indexed files with a perm.npy written by reorder_native.

New row i is old row perm[i]. Dtype and trailing shape are kept exactly, because
the C++ readers take them from the npy header. Needs only numpy.

Usage: apply_perm.py <orig_dir/> <reord_dir/>
"""
import os, sys
import numpy as np

NODE_FILES = ("Feat.npy", "Lab.npy", "TnMsk.npy", "VlMsk.npy", "TsMsk.npy")

src, dst = (d if d.endswith("/") else d + "/" for d in sys.argv[1:3])
perm = np.load(dst + "perm.npy")
written = []
for f in NODE_FILES:
    if not os.path.exists(src + f):
        continue
    arr = np.load(src + f)
    if arr.shape[0] != perm.shape[0]:
        sys.exit(f"{f}: first axis is {arr.shape[0]}, expected {perm.shape[0]}; "
                 "refusing to permute a file that is not node-indexed")
    np.save(dst + f, arr[perm])
    written.append(f)
print(dst, "wrote", " ".join(written) if written else "no node files")
