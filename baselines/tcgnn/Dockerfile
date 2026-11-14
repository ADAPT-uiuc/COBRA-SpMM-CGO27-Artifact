# TC-GNN baseline: 2-layer GCN, fp32 (TF32 tensor cores), end-to-end training on Reddit and
# ogbn-products, plus the ablated kernel (per-TC-block edge rescan removed).
# Upstream YukeWang96/TC-GNN_ATC23 at 0ff60b2. The toolchain mirrors the conda env that produced
# the paper's numbers: Python 3.6.15, torch 1.10.2+cu111, numpy 1.19.5, nvcc 11.1.
# CUDA 11.1 cannot target sm_90, so the extensions are built as sm_80 cubin + compute_80 PTX and
# the driver JIT-compiles them on the H100 (TORCH_CUDA_ARCH_LIST="8.0+PTX", as in the original
# runs). torch comes from the pytorch conda channel, as in that env: its build carries
# compute_37 PTX, which the driver JIT-compiles for sm_90. (The pip cu111 wheel has no PTX and
# fails on the H100 with "no kernel image".) The first CUDA call therefore JIT-compiles
# libtorch_cuda (~30 min, once); entrypoint.sh keeps the JIT cache under /results.
# mkl is pinned to the env's 2024.0.0; later mkl releases drop a symbol old torch builds need.
# Build:  docker build -t cobra-tcgnn .
FROM nvidia/cuda:11.1.1-devel-ubuntu20.04

ARG TCGNN_COMMIT=0ff60b2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget git ca-certificates patch && \
    rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py39_23.11.0-2-Linux-x86_64.sh -O /tmp/mc.sh && \
    bash /tmp/mc.sh -b -p /opt/conda && rm /tmp/mc.sh && \
    /opt/conda/bin/conda create -y -n tcgnn --override-channels -c pytorch -c conda-forge \
        python=3.6.15 "pytorch=1.10.2=py3.6_cuda11.1_cudnn8.0.5_0" cudatoolkit=11.1.1 \
        numpy=1.19.5 mkl=2024.0.0 tqdm=4.65.0 && \
    /opt/conda/bin/conda clean -afy
ENV PATH=/opt/conda/envs/tcgnn/bin:${PATH}

WORKDIR /opt
RUN git clone https://github.com/YukeWang96/TC-GNN_ATC23.git tcgnn && \
    cd tcgnn && git checkout ${TCGNN_COMMIT}

# setup_O3.patch: -O3 for the host and device halves (the setup.py the paper runs used).
# ablate_kernel.patch: replaces the per-TC-block rescan of the row window's edge list with a
# direct O(BLK_W) read. Its output is wrong by construction; only its timing is used.
COPY patches /opt/patches
ENV TORCH_CUDA_ARCH_LIST="8.0+PTX"
RUN cd /opt/tcgnn && patch -p1 < /opt/patches/setup_O3.patch && \
    cp -r TCGNN_conv TCGNN_ablate && cd TCGNN_ablate && \
    patch -p1 < /opt/patches/ablate_kernel.patch && \
    sed -i "s/name='TCGNN'/name='TCGNN_ablate'/; s/CUDAExtension('TCGNN'/CUDAExtension('TCGNN_ablate'/" setup.py && \
    grep -q "TCGNN_ablate'," setup.py && \
    cd /opt/tcgnn/TCGNN_conv && python setup.py install && \
    cd /opt/tcgnn/TCGNN_ablate && python setup.py install

COPY harness/main_tcgnn_npy.py harness/bench_epoch_ablate.py /opt/tcgnn/
COPY to_csv.py entrypoint.sh /opt/cobra/
RUN chmod +x /opt/cobra/entrypoint.sh
WORKDIR /opt/tcgnn
ENTRYPOINT ["/opt/cobra/entrypoint.sh"]
