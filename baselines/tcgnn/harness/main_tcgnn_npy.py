#!/usr/bin/env python3
"""
Run TC-GNN's GCN on a graph stored in the shared npy layout that the COBRA,
GALA and FlashSparse harnesses read:

    Adj_src.npy  uint32 [nrows, ncols, src_0, src_1, ...]   (sorted by src)
    Adj_dst.npy  uint32 [dst_0, dst_1, ...]
    Feat.npy     float32 [nrows, F]
    Lab.npy      int64   [nrows, 1]
    TnMsk.npy / VlMsk.npy / TsMsk.npy   int32 [nrows, 1]

Derived from the main_tcgnn_dgl.py that produced the paper's TC-GNN numbers.
Only the loader differs: those runs read Reddit through dgl.data.RedditDataset
and ogbn-products through ogb's DglNodePropPredDataset, with
dgl.add_self_loop(dgl.remove_self_loop(g)).  The npy directories already hold
exactly that graph -- same edge set (self-loops included), features, labels and
split masks, checked element by element -- so no DGL/OGB dependency is needed.
The CSR, TC-GNN preprocessing, conv layers (upstream gnn_conv.py), model and
the warm-up + timed-epoch loop are unchanged.

Example:
    python main_tcgnn_npy.py --data_dir /data/RedditDataset/ --hidden 256 \
        --epochs 400 --normalize
"""
import argparse
import inspect
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import *

import TCGNN
from gnn_conv import *
from config import *


#########################################
## Arguments.
#########################################
def build_parser():
    parser = argparse.ArgumentParser(
        description="TC-GNN on npy datasets (real features/labels/masks).")

    # Dataset selection.
    parser.add_argument("--data_dir", type=str, required=True,
                        help="npy dataset directory (Adj_src/Adj_dst/Feat/Lab/*Msk.npy)")

    # Model shape -- same knobs as main_tcgnn.py.
    parser.add_argument("--num_layers", type=int, default=2, help="num layers")
    parser.add_argument("--hidden", type=int, default=16, help="hidden dimension")
    parser.add_argument("--model", type=str, default='gcn', help='GNN model',
                        choices=['gcn', 'gin', 'agnn'])
    parser.add_argument("--dropout", type=float, default=0.5, help="dropout probability")

    # Training.
    parser.add_argument("--epochs", type=int, default=200, help="number of timed epochs")
    parser.add_argument("--warmup", type=int, default=9, help="untimed dry-run epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Adam learning rate")
    parser.add_argument("--seed", type=int, default=0, help="random seed")

    # Measurement / correctness.
    parser.add_argument("--single_kernel", action='store_true',
                        help="whether to profile a single SAG kernel")
    parser.add_argument("--eval_every", type=int, default=1,
                        help="print loss + train/val/test accuracy every N epochs "
                             "(0 disables it and restores main_tcgnn.py's bulk timing)")
    parser.add_argument("--pad_dims", dest='pad_dims', action='store_true', default=True,
                        help="pad feature/hidden/class dims up to a multiple of BLK_H (default)")
    parser.add_argument("--no_pad_dims", dest='pad_dims', action='store_false',
                        help="leave dims unpadded, reproducing upstream's dropped tail columns")
    parser.add_argument("--preprocess_gpu", action='store_true',
                        help="use TCGNN.preprocess_gpu instead of the CPU preprocessing")
    parser.add_argument("--csv", type=str, default=None,
                        help="write per-epoch timing and accuracy to this CSV "
                             "(one row per epoch; needs --eval_every 1 for a full curve)")

    # Model semantics.
    parser.add_argument("--normalize", action='store_true',
                        help="symmetric degree normalisation D^-1/2 A D^-1/2 around each "
                             "aggregation (upstream does an unnormalised sum). The npy graphs already "
                             "carry self-loops, so this gives the standard GCN propagation matrix.")
    return parser


#########################################
## Dataset.
#########################################
class NpyTCGNNDataset(object):
    """Loads an npy dataset into the tensors TC-GNN's kernels expect.

    Exposes the same attributes main_tcgnn.py reads off TCGNN_dataset
    (num_nodes, num_edges, column_index, row_pointers, degrees, x, y,
    num_features, num_classes, {train,val,test}_mask).
    """

    def __init__(self, data_dir, pad_to=None, verbose=True):
        p = lambda f: os.path.join(data_dir, f)
        start = time.perf_counter()
        src = np.load(p('Adj_src.npy'), mmap_mode='r')
        n, ncols = int(src[0]), int(src[1])
        assert n == ncols, "TC-GNN's GCN needs a square adjacency"
        src = np.asarray(src[2:])
        dst = np.load(p('Adj_dst.npy'))
        assert src.shape == dst.shape
        load_time = time.perf_counter() - start
        if verbose:
            print("# Loading (npy)(s): {:.3f}".format(load_time))

        self.num_nodes = n
        self.num_edges = int(dst.shape[0])

        # CSR, row == source node.  Adj_src is sorted, and columns are sorted
        # within each row, so this is the canonical CSR of the edge set.
        start = time.perf_counter()
        if not np.all(src[1:] >= src[:-1]):
            order = np.lexsort((dst, src))
            src, dst = src[order], dst[order]
        counts = np.bincount(src, minlength=n).astype(np.int64)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        self.row_pointers = torch.from_numpy(indptr.astype(np.int32)).contiguous()
        self.column_index = torch.from_numpy(dst.astype(np.int32)).contiguous()
        if verbose:
            print("# Build CSR (s): {:.3f}".format(time.perf_counter() - start))

        # Real node data.
        feat = torch.from_numpy(np.load(p('Feat.npy'))).float()
        y = torch.from_numpy(np.load(p('Lab.npy')).reshape(-1)).long()
        self.num_classes = int(y.max()) + 1

        # The SpMM kernel computes floor(embedding_dim / BLK_H) column tiles, so
        # any columns past the last full tile are never aggregated.  Padding up
        # to a multiple of BLK_H keeps every real column inside a tile; the pad
        # columns are sliced off again before the loss.
        self.pad_to = pad_to
        x = self._pad_cols(feat, pad_to) if pad_to else feat
        self.num_features = x.size(1)
        self.real_num_features = int(feat.size(1))

        self.x = x.cuda().contiguous()
        self.y = y.cuda()

        # Official split masks.
        self.train_mask = self._mask(p('TnMsk.npy')).cuda()
        self.val_mask = self._mask(p('VlMsk.npy')).cuda()
        self.test_mask = self._mask(p('TsMsk.npy')).cuda()

        degrees = (self.row_pointers[1:] - self.row_pointers[:-1]).tolist()
        self.degrees = torch.sqrt(torch.FloatTensor(list(map(func, degrees)))).cuda()
        self.avg_degree = self.num_edges / self.num_nodes

        if verbose:
            print("# nodes: {} | edges: {} | avg_degree: {:.2f}".format(
                self.num_nodes, self.num_edges, self.avg_degree))
            print("# features: {}{} | classes: {}".format(
                self.real_num_features,
                " (padded to {})".format(self.num_features)
                if self.num_features != self.real_num_features else "",
                self.num_classes))
            print("# split train/val/test: {}/{}/{}".format(
                int(self.train_mask.sum()), int(self.val_mask.sum()),
                int(self.test_mask.sum())))

    @staticmethod
    def _pad_cols(t, multiple):
        pad = (-t.size(1)) % multiple
        return t if pad == 0 else F.pad(t, (0, pad))

    @staticmethod
    def _mask(path):
        return torch.from_numpy(np.load(path).reshape(-1).astype(bool))


#########################################
## Models -- same layer stack as main_tcgnn.py, sized from the real data.
#########################################
def build_model(args, dataset, graph_tensors, out_dim):
    row_pointers, column_index, blockPartition, edgeToColumn, edgeToRow = graph_tensors
    Conv = {'gcn': GCNConv, 'gin': GINConv, 'agnn': AGNNConv}[args.model]

    # Symmetric normalisation.  TC-GNN's SpMM takes no edge values -- the kernel
    # hardcodes `sparse_A[...] = 1` (TCGNN_kernel.cu:405) -- so a layer computes
    # the unnormalised sum A(XW).  But D^-1/2 is diagonal, so
    #
    #     D^-1/2 A D^-1/2 X W  ==  D^-1/2 . [ A . (D^-1/2 X W) ]
    #
    # i.e. scale the rows going into the layer and the rows coming out, leaving
    # the kernel untouched.  Row scaling commutes with the right-multiply by W,
    # so this is exact whether the layer does the GEMM before the SpMM
    # (GCN/AGNN) or after it (GIN).
    #
    # dataset.degrees is already sqrt(max(deg, 1)) -- see `func` in config.py,
    # which clamps isolated nodes to 1 so this cannot divide by zero.
    deg_inv_sqrt = (1.0 / dataset.degrees).unsqueeze(1) if args.normalize else None

    class Net(torch.nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = Conv(dataset.num_features, args.hidden)
            self.hidden_layers = nn.ModuleList()
            for _ in range(args.num_layers - 2):
                self.hidden_layers.append(Conv(args.hidden, args.hidden))
            self.conv2 = Conv(args.hidden, out_dim)
            self.relu = nn.ReLU()

        def prop(self, conv, x):
            """One aggregation layer, optionally symmetrically normalised."""
            if deg_inv_sqrt is not None:
                x = x * deg_inv_sqrt
            x = conv(x, row_pointers, column_index,
                     blockPartition, edgeToColumn, edgeToRow)
            if deg_inv_sqrt is not None:
                x = x * deg_inv_sqrt
            return x

        def forward(self):
            x = dataset.x
            x = self.relu(self.prop(self.conv1, x))
            x = F.dropout(x, p=args.dropout, training=self.training)
            for Gconv in self.hidden_layers:
                x = self.relu(self.prop(Gconv, x))
            x = self.prop(self.conv2, x)
            # Drop the padding columns before the loss.
            x = x[:, :dataset.num_classes]
            return F.log_softmax(x, dim=1)

    return Net()


def main():
    args = build_parser().parse_args()
    print(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    #########################################
    ## Load graph + node data.
    #########################################
    dataset = NpyTCGNNDataset(args.data_dir, pad_to=BLK_H if args.pad_dims else None)
    num_nodes = dataset.num_nodes
    num_edges = dataset.num_edges
    column_index = dataset.column_index
    row_pointers = dataset.row_pointers

    # Round the layer widths up too, for the same reason the features are padded.
    if args.pad_dims:
        args.hidden = ((args.hidden + BLK_H - 1) // BLK_H) * BLK_H
        out_dim = ((dataset.num_classes + BLK_H - 1) // BLK_H) * BLK_H
    else:
        out_dim = dataset.num_classes

    #########################################
    ## Compute TC-GNN related graph MetaData.
    #########################################
    num_row_windows = (num_nodes + BLK_H - 1) // BLK_H
    edgeToColumn = torch.zeros(num_edges, dtype=torch.int)
    edgeToRow = torch.zeros(num_edges, dtype=torch.int)
    blockPartition = torch.zeros(num_row_windows, dtype=torch.int)

    start = time.perf_counter()
    prep = TCGNN.preprocess_gpu if args.preprocess_gpu else TCGNN.preprocess
    prep(column_index, row_pointers, num_nodes,
         BLK_H, BLK_W, blockPartition, edgeToColumn, edgeToRow)
    build_neighbor_parts = time.perf_counter() - start
    print("Prep. (ms):\t{:.3f}".format(build_neighbor_parts * 1e3))

    column_index = column_index.cuda()
    row_pointers = row_pointers.cuda()
    blockPartition = blockPartition.cuda()
    edgeToColumn = edgeToColumn.cuda()
    edgeToRow = edgeToRow.cuda()
    graph_tensors = (row_pointers, column_index, blockPartition, edgeToColumn, edgeToRow)

    #########################################
    ## Single Scatter-And-Gather (SAG) Profiling.
    #########################################
    if args.single_kernel:
        SAG(row_pointers, column_index, blockPartition,
            edgeToColumn, edgeToRow).profile(dataset.x)
        return

    #########################################
    ## Build model.
    #########################################
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = build_model(args, dataset, graph_tensors, out_dim).to(device)

    # `capturable` (a CUDA-graph-capture flag, unused here) only exists in
    # torch >= 1.12; the conda env pins torch 1.10.2 (newest cu111 build).
    _adam_kwargs = {'capturable': True} if 'capturable' in inspect.signature(
        torch.optim.Adam.__init__).parameters else {}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, **_adam_kwargs)

    def train():
        model.train()
        optimizer.zero_grad()
        out = model()
        # Loss over the dataset's own training nodes, not every node.
        loss = F.nll_loss(out[dataset.train_mask], dataset.y[dataset.train_mask])
        loss.backward()
        optimizer.step()
        return loss

    @torch.no_grad()
    def accuracy():
        model.eval()
        pred = model().argmax(dim=1)
        return [float((pred[m] == dataset.y[m]).float().mean())
                for m in (dataset.train_mask, dataset.val_mask, dataset.test_mask)]

    #########################################
    ## Train.
    #########################################
    for _ in range(args.warmup):
        train()

    if args.eval_every:
        # Per-epoch reporting.  The evaluation forward pass is excluded from the
        # accumulated training time, so "Train (ms)" stays comparable with
        # main_tcgnn.py -- but the per-epoch syncs do add a little overhead
        # relative to --eval_every 0.
        csv_fh = None
        if args.csv:
            csv_fh = open(args.csv, 'w')
            csv_fh.write("epoch,train_ms,cum_train_s,loss,train_acc,val_acc,test_acc\n")

        train_time = 0.0
        for epoch in range(1, args.epochs + 1):
            # Timed region: one full training iteration -- SpMM aggregation, the
            # GEMMs, dropout, log_softmax, nll_loss, backward and the optimizer
            # step.  Preprocessing and evaluation are both outside it.
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss = train()
            torch.cuda.synchronize()
            epoch_s = time.perf_counter() - t0
            train_time += epoch_s

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                tr, va, te = accuracy()
                print("Epoch {:4d} | {:8.1f} ms | loss {:.4f} | acc train/val/test "
                      "{:.4f} / {:.4f} / {:.4f}".format(
                          epoch, epoch_s * 1e3, float(loss), tr, va, te))
                if csv_fh:
                    csv_fh.write("{},{:.3f},{:.3f},{:.6f},{:.6f},{:.6f},{:.6f}\n".format(
                        epoch, epoch_s * 1e3, train_time, float(loss), tr, va, te))
                    csv_fh.flush()

        if csv_fh:
            csv_fh.close()
    else:
        # main_tcgnn.py's original bulk timing: no syncs, no evaluation.
        torch.cuda.synchronize()
        start_train = time.perf_counter()
        for _ in tqdm(range(1, args.epochs + 1)):
            train()
        torch.cuda.synchronize()
        train_time = time.perf_counter() - start_train

    print("Train (ms):\t{:6.3f}".format(train_time * 1e3 / args.epochs))


if __name__ == "__main__":
    main()
