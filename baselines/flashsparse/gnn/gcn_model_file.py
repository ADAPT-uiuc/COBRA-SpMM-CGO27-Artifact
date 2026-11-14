#!/usr/bin/env python3
"""Measure the first 100 epochs of FlashSparse FP16 GCN accuracy on Reddit."""

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import FS_Block
import FS_SpMM


DEFAULT_DATA_DIR = Path("/data/RedditDataset")
BASELINE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASELINE_DIR / "result/FlashSparse/gcn"


def default_output(args):
    return RESULT_DIR / (
        f"reddit_gcn_{args.precision}_l{args.layers}_h{args.hidden_dim}"
        f"_part{args.part_size}_seed{args.seed}.csv"
    )

# FlashSparse ships FP16 and TF32 kernels only -- there is no BF16 path in the
# repo. TF32 carries BF16's 8-bit exponent (so the same overflow headroom) plus a
# 10-bit mantissa, and needs none of the FP16 loss-scaling workarounds.
PRECISIONS = {
    "fp16": {
        "dtype": torch.float16,
        "block": lambda: FS_Block.blockProcess_fp16_balance,
        "spmm": lambda: FS_SpMM.forward_fp16_gnn_acc,
        "window": 8, "wide": 8,
        "loss_scale": 65536.0,
    },
    "tf32": {
        "dtype": torch.float32,
        "block": lambda: FS_Block.blockProcess_tf32_balance,
        "spmm": lambda: FS_SpMM.forward_tf32_gnn_acc,
        "window": 8, "wide": 4,
        "loss_scale": 1.0,
    },
}

NO_SPLIT_NOTE = (
    "Timings are for the no-row-split configuration (part_size disables partition "
    "splitting). Splitting is required to be off for correctness: with partsize_t=32 "
    "the split row partitions race (one partition does a plain store while the others "
    "atomicAdd), giving Reddit RMSE ~61 instead of ~0.157. This is therefore not the "
    "kernel configuration FlashSparse benchmarks for peak SpMM throughput."
)


@contextmanager
def cuda_timed(device, sink, key):
    """Wall-clock a GPU region, syncing on both ends so async launches are counted."""
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    yield
    torch.cuda.synchronize(device)
    sink[key] = time.perf_counter() - start


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a two-layer FlashSparse FP16 GCN on Reddit."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--timing-output",
        type=Path,
        default=None,
        help="Timing summary JSON (default: <output stem>_timing.json).",
    )
    parser.add_argument(
        "--precision", choices=sorted(PRECISIONS), default="fp16",
        help="fp16 (default) or tf32; tf32 has BF16's exponent range.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--part-size", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RedditFlashSparseDataset:
    def __init__(self, data_dir, part_size, device, precision="fp16"):
        self.data_dir = Path(data_dir)
        self.device = device
        self.precision = precision
        spec = PRECISIONS[precision]
        self.dtype = spec["dtype"]
        self.spmm = spec["spmm"]()

        src_file = np.load(self.data_dir / "Adj_src.npy", mmap_mode="r")
        dst = np.load(self.data_dir / "Adj_dst.npy", mmap_mode="r")
        features = np.load(self.data_dir / "Feat.npy", mmap_mode="r")
        labels = np.load(self.data_dir / "Lab.npy", mmap_mode="r")
        train_mask = np.load(self.data_dir / "TnMsk.npy", mmap_mode="r")
        val_mask = np.load(self.data_dir / "VlMsk.npy", mmap_mode="r")
        test_mask = np.load(self.data_dir / "TsMsk.npy", mmap_mode="r")

        self.num_nodes_ori = int(src_file[0])
        num_nodes_dst = int(src_file[1])
        src = src_file[2:]
        self.num_edges = int(dst.shape[0])
        self.num_features = int(features.shape[1])
        self.num_classes = int(labels.max()) + 1

        self._validate_arrays(
            num_nodes_dst,
            src,
            dst,
            features,
            labels,
            train_mask,
            val_mask,
            test_mask,
        )

        self.num_nodes = self.num_nodes_ori + 16 - (self.num_nodes_ori % 16)

        adjacency = sp.coo_matrix(
            (np.ones(self.num_edges, dtype=np.float32), (src, dst)),
            shape=(self.num_nodes, self.num_nodes),
            dtype=np.float32,
        ).tocsr()

        row_pointers = torch.from_numpy(adjacency.indptr.astype(np.int32, copy=False))
        column_index = torch.from_numpy(adjacency.indices.astype(np.int32, copy=False))
        degrees = (row_pointers[1:] - row_pointers[:-1]).to(torch.float32)
        degrees = torch.rsqrt(degrees).to(self.dtype)

        (
            self.row_pointers,
            self.column_index,
            self.degrees,
            self.t_window_rowTensor,
            self.t_atomicTensor,
        ) = spec["block"]()(
            row_pointers, column_index, degrees,
            spec["window"], spec["wide"], part_size,
        )

        self.row_pointers = self.row_pointers.to(device)
        self.column_index = self.column_index.to(device)
        self.degrees = self.degrees.to(device)
        self.t_window_rowTensor = self.t_window_rowTensor.to(device)
        self.t_atomicTensor = self.t_atomicTensor.to(device)
        self.x = torch.from_numpy(np.asarray(features)).to(device=device, dtype=self.dtype)
        self.y = torch.from_numpy(np.asarray(labels).reshape(-1)).to(
            device=device, dtype=torch.long
        )
        self.train_mask = torch.from_numpy(
            np.asarray(train_mask).reshape(-1).astype(np.bool_, copy=False)
        ).to(device)
        self.val_mask = torch.from_numpy(
            np.asarray(val_mask).reshape(-1).astype(np.bool_, copy=False)
        ).to(device)
        self.test_mask = torch.from_numpy(
            np.asarray(test_mask).reshape(-1).astype(np.bool_, copy=False)
        ).to(device)

    def _validate_arrays(
        self,
        num_nodes_dst,
        src,
        dst,
        features,
        labels,
        train_mask,
        val_mask,
        test_mask,
    ):
        expected_nodes = 232_965
        expected_edges = 114_848_857
        if self.num_nodes_ori != expected_nodes or num_nodes_dst != expected_nodes:
            raise ValueError(
                f"Unexpected Reddit dimensions: {self.num_nodes_ori}x{num_nodes_dst}"
            )
        if src.shape != (expected_edges,) or dst.shape != (expected_edges,):
            raise ValueError(
                f"Unexpected Reddit edge arrays: src={src.shape}, dst={dst.shape}"
            )
        if features.shape != (expected_nodes, 602):
            raise ValueError(f"Unexpected Reddit feature shape: {features.shape}")


class FlashSparseGCNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, graph):
        ctx.save_for_backward(x, weights)
        ctx.graph = graph
        x_prime = torch.mm(x, weights)
        output = graph.spmm(
            graph.row_pointers,
            graph.column_index,
            graph.degrees,
            graph.t_window_rowTensor,
            graph.t_atomicTensor,
            x_prime,
            graph.num_nodes,
            x_prime.size(1),
            graph.num_nodes_ori,
        )[0]
        return output.to(graph.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x, weights = ctx.saved_tensors
        graph = ctx.graph
        
        # Cast incoming grad to the kernel's dtype
        grad_output_k = grad_output.to(graph.dtype)
        
        grad_aggregate_k = graph.spmm(
            graph.row_pointers,
            graph.column_index,
            graph.degrees,
            graph.t_window_rowTensor,
            graph.t_atomicTensor,
            grad_output_k,
            graph.num_nodes,
            grad_output_k.size(1),
            graph.num_nodes_ori,
        )[0]
        
        # FP16 would OVERFLOW summing 232,965 nodes, so its dense matmuls go via FP32.
        # TF32 already has an 8-bit exponent and needs no such detour.
        grad_aggregate_fp32 = grad_aggregate_k.float()
        grad_input = torch.mm(grad_aggregate_fp32, weights.float().t()).to(graph.dtype)
        grad_weights = torch.mm(x.float().t(), grad_aggregate_fp32)
        
        return grad_input, grad_weights, None


class FlashSparseGCNConv(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weights = Parameter(torch.empty(input_dim, output_dim))
        bound = 1.0 / math.sqrt(output_dim)
        self.weights.data.uniform_(-bound, bound)

    def forward(self, x, graph):
        return FlashSparseGCNFunction.apply(x, self.weights.to(graph.dtype), graph)


class FlashSparseGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, layers, dropout=0.5):
        super().__init__()
        self.input_layer = FlashSparseGCNConv(input_dim, hidden_dim)
        self.hidden_layers = torch.nn.ModuleList(
            FlashSparseGCNConv(hidden_dim, hidden_dim) for _ in range(layers - 2)
        )
        self.output_layer = FlashSparseGCNConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, graph):
        x = F.relu(self.input_layer(graph.x, graph))
        x = F.dropout(x, self.dropout, training=self.training)
        for layer in self.hidden_layers:
            x = F.relu(layer(x, graph))
            x = F.dropout(x, self.dropout, training=self.training)
        return F.log_softmax(self.output_layer(x, graph), dim=1)


def accuracy(logits, labels, mask):
    predictions = logits.argmax(dim=1)
    return (predictions[mask] == labels[mask]).float().mean().item()


def summarize(values):
    """Aggregate per-epoch times, keeping epoch 1 (warm-up effects) separate."""
    steady = values[1:] if len(values) > 1 else values
    return {
        "total_s": sum(values),
        "avg_all_s": statistics.mean(values),
        "avg_steady_s": statistics.mean(steady),
        "median_s": statistics.median(values),
        "min_s": min(values),
        "max_s": max(values),
        "stdev_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "epoch_1_s": values[0],
    }


def build_timing_summary(args, device_name, train_times, eval_times, total_epoch_loop_s):  # noqa: E501
    train = summarize(train_times)
    evaluation = summarize(eval_times)
    return {
        "run": {
            "device_name": device_name,
            "dataset": "RedditDataset",
            "precision": args.precision.upper(),
            "epochs": args.epochs,
            "num_layers": args.layers,
            "hidden_dim": args.hidden_dim,
            "part_size": args.part_size,
            "seed": args.seed,
            "notes": NO_SPLIT_NOTE,
        },
        "training": {
            "total_train_s": train["total_s"],
            "avg_epoch_train_s_all": train["avg_all_s"],
            "avg_epoch_train_s_steady": train["avg_steady_s"],
            "median_epoch_train_s": train["median_s"],
            "min_epoch_train_s": train["min_s"],
            "max_epoch_train_s": train["max_s"],
            "stdev_epoch_train_s": train["stdev_s"],
            "epoch_1_train_s": train["epoch_1_s"],
        },
        "evaluation": {
            "total_eval_s": evaluation["total_s"],
            "avg_epoch_eval_s_all": evaluation["avg_all_s"],
            "avg_epoch_eval_s_steady": evaluation["avg_steady_s"],
            "median_epoch_eval_s": evaluation["median_s"],
        },
        "wall_clock": {
            "total_epoch_loop_s": total_epoch_loop_s,
            "epochs_per_second": args.epochs / total_epoch_loop_s,
        },
    }


def main():
    args = parse_args()

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device)
    set_seed(args.seed)
    
    print(f"device={device_name}")
    print(
        f"dataset=Reddit precision={args.precision.upper()} epochs={args.epochs} layers={args.layers} "
        f"hidden_dim={args.hidden_dim} part_size={args.part_size} seed={args.seed}"
    )

    graph = RedditFlashSparseDataset(
        args.data_dir, args.part_size, device, args.precision
    )
    model = FlashSparseGCN(
        graph.num_features,
        args.hidden_dim,
        graph.num_classes,
        args.layers,
        dropout=0.5,
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    loss_scaler = PRECISIONS[args.precision]["loss_scale"]
    output_path = (args.output or default_output(args)).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path = (
        args.timing_output.resolve()
        if args.timing_output is not None
        else output_path.with_name(output_path.stem + "_timing.json")
    )
    timing_path.parent.mkdir(parents=True, exist_ok=True)

    train_times = []
    eval_times = []
    
    fieldnames = [
        "dataset", "precision", "seed", "epoch", "num_layers",
        "hidden_dim", "part_size", "train_loss", "train_accuracy",
        "validation_accuracy", "test_accuracy",
        "epoch_train_s", "epoch_eval_s", "epoch_total_s",
    ]

    loop_start = time.perf_counter()
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            epoch_timing = {}

            with cuda_timed(device, epoch_timing, "train"):
                model.train()

                # Cast logits to float32 to prevent PyTorch's native nll_loss backward from underflowing
                logits = model(graph).float()
                loss = F.nll_loss(logits[graph.train_mask], graph.y[graph.train_mask])
                optimizer.zero_grad(set_to_none=True)

                # FP16 needs a standard AMP scale factor (65536) to stop the SpMM
                # backward pass underflowing. TF32's 8-bit exponent does not.
                if loss_scaler != 1.0:
                    (loss * loss_scaler).backward()
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.data.div_(loss_scaler)
                else:
                    loss.backward()

                optimizer.step()

            with cuda_timed(device, epoch_timing, "eval"):
                model.eval()
                with torch.no_grad():
                    eval_logits = model(graph).float()
                    train_acc = accuracy(eval_logits, graph.y, graph.train_mask)
                    val_acc = accuracy(eval_logits, graph.y, graph.val_mask)
                    test_acc = accuracy(eval_logits, graph.y, graph.test_mask)

            epoch_train_s = epoch_timing["train"]
            epoch_eval_s = epoch_timing["eval"]
            train_times.append(epoch_train_s)
            eval_times.append(epoch_eval_s)

            writer.writerow({
                "dataset": "RedditDataset", "precision": args.precision.upper(), "seed": args.seed,
                "epoch": epoch, "num_layers": args.layers, "hidden_dim": args.hidden_dim,
                "part_size": args.part_size, "train_loss": f"{loss.item():.8f}",
                "train_accuracy": f"{train_acc:.8f}", "validation_accuracy": f"{val_acc:.8f}",
                "test_accuracy": f"{test_acc:.8f}",
                "epoch_train_s": f"{epoch_train_s:.6f}",
                "epoch_eval_s": f"{epoch_eval_s:.6f}",
                "epoch_total_s": f"{epoch_train_s + epoch_eval_s:.6f}",
            })
            output_file.flush()
            
            print(
                f"epoch={epoch:03d} loss={loss.item():.6f} "
                f"train={train_acc * 100:.2f}% val={val_acc * 100:.2f}% "
                f"test={test_acc * 100:.2f}% "
                f"train_s={epoch_train_s:.4f} eval_s={epoch_eval_s:.4f}",
                flush=True,
            )

    total_epoch_loop_s = time.perf_counter() - loop_start
    summary = build_timing_summary(
        args, device_name, train_times, eval_times, total_epoch_loop_s
    )

    with timing_path.open("w") as timing_file:
        json.dump(summary, timing_file, indent=2)
        timing_file.write("\n")

    train_stats = summary["training"]
    eval_stats = summary["evaluation"]
    print(
        "\n--- timing summary ---\n"
        f"epochs={args.epochs}\n"
        f"total_train_s={train_stats['total_train_s']:.4f}\n"
        f"avg_epoch_train_s_all={train_stats['avg_epoch_train_s_all']:.6f}\n"
        f"avg_epoch_train_s_steady={train_stats['avg_epoch_train_s_steady']:.6f}"
        " (epochs 2+)\n"
        f"median_epoch_train_s={train_stats['median_epoch_train_s']:.6f}\n"
        f"epoch_1_train_s={train_stats['epoch_1_train_s']:.6f}\n"
        f"total_eval_s={eval_stats['total_eval_s']:.4f}\n"
        f"avg_epoch_eval_s_steady={eval_stats['avg_epoch_eval_s_steady']:.6f}\n"
        f"total_epoch_loop_s={total_epoch_loop_s:.4f}\n"
        f"epochs_per_second={summary['wall_clock']['epochs_per_second']:.4f}"
    )
    print(f"results={output_path}")
    print(f"timing={timing_path}")

if __name__ == "__main__":
    main()