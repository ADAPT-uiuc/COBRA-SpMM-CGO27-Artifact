#!/usr/bin/env python3
"""
Check that a reordered dataset (from gpu_reorder.py) is the original graph and
data under new node ids, using only perm.npy -- independently of how the reorder
script produced its output.

Usage:
    python verify_reorder.py <orig_dir/> <reord_dir/> [--same-adj-as <dir/>]

Checks
  1. perm.npy is a permutation of [0, n).
  2. The reordered adjacency equals the original edges relabelled by perm and
     sorted into CSR order: same edges, same multiplicity, same order.
  3. Every node-indexed file present in both dirs satisfies new[i] == orig[perm[i]]
     exactly, with the original dtype and shape.
  --same-adj-as: the reordered adjacency is byte-identical to another dir's
     (e.g. an earlier adjacency-only run), i.e. the reorder was reproduced.
Exits non-zero on the first failure.
"""
import argparse, os, sys, time
import numpy as np

NODE_FILES = ("Feat.npy", "Lab.npy", "TnMsk.npy", "VlMsk.npy", "TsMsk.npy")


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig_dir")
    ap.add_argument("reord_dir")
    ap.add_argument("--same-adj-as")
    a = ap.parse_args()
    od = a.orig_dir.rstrip("/") + "/"
    rd = a.reord_dir.rstrip("/") + "/"

    t0 = time.time()
    osrc = np.load(od + "Adj_src.npy")
    odst = np.load(od + "Adj_dst.npy")
    rsrc = np.load(rd + "Adj_src.npy")
    rdst = np.load(rd + "Adj_dst.npy")
    perm = np.load(rd + "perm.npy")
    n = int(osrc[0])

    # 1. perm
    if perm.shape != (n,):
        fail(f"perm shape {perm.shape}, expected ({n},)")
    seen = np.zeros(n, dtype=bool)
    seen[perm] = True
    if not seen.all() or perm.min() < 0 or perm.max() >= n:
        fail("perm is not a permutation of [0, n)")
    print(f"ok  perm is a permutation of [0, {n})")

    # 2. adjacency
    if rsrc[0] != osrc[0] or rsrc[1] != osrc[1] or len(rsrc) != len(osrc) \
            or len(rdst) != len(odst):
        fail("header or edge count differs")
    newid = np.empty(n, dtype=np.int64)
    newid[perm] = np.arange(n, dtype=np.int64)
    nr = newid[osrc[2:].astype(np.int64)]
    nc = newid[odst.astype(np.int64)]
    key = nr * np.int64(n) + nc
    o = np.argsort(key, kind="stable")
    if not np.array_equal(nr[o].astype(np.uint32), rsrc[2:]):
        fail("row ids differ from the original edges relabelled by perm")
    if not np.array_equal(nc[o].astype(np.uint32), rdst):
        fail("column ids differ from the original edges relabelled by perm")
    print(f"ok  adjacency == original {len(odst)} edges relabelled by perm, "
          f"CSR-sorted")

    # 3. node-indexed data
    checked = 0
    for f in NODE_FILES:
        if not os.path.exists(od + f):
            continue
        if not os.path.exists(rd + f):
            fail(f"{f} present in the original but missing from the reordered dir")
        orig = np.load(od + f)
        new = np.load(rd + f)
        if new.dtype != orig.dtype or new.shape != orig.shape:
            fail(f"{f}: dtype/shape {new.dtype}{new.shape} vs {orig.dtype}{orig.shape}")
        if not np.array_equal(new, orig[perm]):
            fail(f"{f}: new[i] != orig[perm[i]]")
        print(f"ok  {f:10s} new[i] == orig[perm[i]]  ({orig.dtype}{orig.shape})")
        checked += 1
    if checked == 0:
        print("note: no node-indexed files in the original dir")

    # Accuracy-relevant invariants, for the record.
    for f in ("TnMsk.npy", "VlMsk.npy", "TsMsk.npy"):
        if os.path.exists(rd + f):
            print(f"    {f:10s} count {int(np.load(rd + f).sum())} "
                  f"(orig {int(np.load(od + f).sum())})")

    print(f"consistency checks passed ({time.time() - t0:.1f}s)")

    # Informational, not a consistency failure: a dataset can be internally
    # correct and still be a different ordering from an earlier run.
    if a.same_adj_as:
        sd = a.same_adj_as.rstrip("/") + "/"
        ssrc = np.load(sd + "Adj_src.npy", mmap_mode="r")
        sdst = np.load(sd + "Adj_dst.npy", mmap_mode="r")
        same = np.array_equal(ssrc, rsrc) and np.array_equal(sdst, rdst)
        if same:
            print(f"reproduction: adjacency is byte-identical to {sd}")
        else:
            print(f"reproduction: adjacency DIFFERS from {sd} -- a different "
                  "node ordering, so results tuned on that dir do not transfer "
                  "to this one")


if __name__ == "__main__":
    main()
