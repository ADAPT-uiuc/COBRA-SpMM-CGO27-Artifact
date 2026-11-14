"""End-to-end per-epoch time of the 2-layer GCN with the stock SpMM kernel vs
the ablated one (rescan removed).  The ablated kernel is swapped in by patching
TCGNN.forward, which is what gnn_conv.py calls, so the whole training step --
GEMMs, dropout, loss, backward, optimizer -- is measured for real.

Ablated outputs are numerically wrong; only the timings are meaningful.
"""
import argparse, os, time, torch, torch.nn.functional as F
import TCGNN, TCGNN_ablate
from main_tcgnn_npy import build_parser, NpyTCGNNDataset, build_model
from config import BLK_H, BLK_W

cli = argparse.ArgumentParser()
cli.add_argument('--data_dir', required=True)
cli.add_argument('--hidden', type=int, default=256)
cli.add_argument('--reps', type=int, default=5)
c = cli.parse_args()

argv = ['--data_dir', c.data_dir, '--model', 'gcn', '--hidden', str(c.hidden),
        '--num_layers', '2', '--normalize']
args = build_parser().parse_args(argv)

ds = NpyTCGNNDataset(c.data_dir, pad_to=BLK_H, verbose=False)
N, E = ds.num_nodes, ds.num_edges
e2c = torch.zeros(E, dtype=torch.int); e2r = torch.zeros(E, dtype=torch.int)
bp = torch.zeros((N + BLK_H - 1) // BLK_H, dtype=torch.int)
TCGNN.preprocess(ds.column_index, ds.row_pointers, N, BLK_H, BLK_W, bp, e2c, e2r)

dev = torch.device('cuda')
g = (ds.row_pointers.to(dev), ds.column_index.to(dev), bp.to(dev), e2c.to(dev), e2r.to(dev))
args.hidden = ((c.hidden + BLK_H - 1) // BLK_H) * BLK_H
out_dim = ((ds.num_classes + BLK_H - 1) // BLK_H) * BLK_H

model = build_model(args, ds, g, out_dim).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

def train_step():
    model.train(); opt.zero_grad()
    loss = F.nll_loss(model()[ds.train_mask], ds.y[ds.train_mask])
    loss.backward(); opt.step()

def time_epochs(R):
    for _ in range(2):
        train_step()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(R):
        train_step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / R

def time_spmm(mod, dim, R=10):
    X = torch.randn(N, dim, device=dev)
    for _ in range(3):
        mod.forward(X, *g)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(R):
        mod.forward(X, *g)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / R

orig = TCGNN.forward
ep_stock = time_epochs(c.reps)
TCGNN.forward = TCGNN_ablate.forward           # swap kernel
ep_abl = time_epochs(c.reps)
TCGNN.forward = orig

s_hi, a_hi = time_spmm(TCGNN, args.hidden), time_spmm(TCGNN_ablate, args.hidden)
s_lo, a_lo = time_spmm(TCGNN, out_dim), time_spmm(TCGNN_ablate, out_dim)
spmm_stock, spmm_abl = 2 * (s_hi + s_lo), 2 * (a_hi + a_lo)

print("{:<14} deg={:6.1f} hidden={} out_dim={}".format(os.path.basename(os.path.normpath(c.data_dir)), E/N, args.hidden, out_dim))
print("   SpMM x2 @dim{:<4}  stock {:9.2f}  ablated {:8.2f} ms".format(args.hidden, 2*s_hi, 2*a_hi))
print("   SpMM x2 @dim{:<4}  stock {:9.2f}  ablated {:8.2f} ms".format(out_dim, 2*s_lo, 2*a_lo))
print("   SpMM total        stock {:9.2f}  ablated {:8.2f} ms".format(spmm_stock, spmm_abl))
print("   non-SpMM (GEMM/loss/opt/norm)   {:9.2f} ms".format(ep_stock - spmm_stock))
print("   EPOCH             stock {:9.2f}  ablated {:8.2f} ms   speedup {:5.2f}x".format(
    ep_stock, ep_abl, ep_stock / ep_abl))
