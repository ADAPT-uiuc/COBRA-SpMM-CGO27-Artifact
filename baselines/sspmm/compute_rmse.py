# RMSE of ./data/output_<name>.smtx.bin (FP32, mixed=0) against gala_npy hC.
# usage: python compute_rmse.py <gala_npy_dir> <name>
import sys
import numpy as np

gala, name = sys.argv[1], sys.argv[2]
out = np.fromfile(f"./data/output_{name}.smtx.bin", dtype=np.float32).reshape(-1, 256)
hC = np.load(f"{gala}/{name}/hC.npy").reshape(-1, 256)
rows = min(out.shape[0], hC.shape[0])  # output is padded to a multiple of 8 rows
out, hC = out[:rows], hC[:rows]
nan_pct = 100 * np.isnan(out).mean()
rmse = np.sqrt(np.nanmean((out - hC) ** 2))
print(f"{name}: RMSE={rmse:.6f}, NaN={nan_pct:.2f}%")
