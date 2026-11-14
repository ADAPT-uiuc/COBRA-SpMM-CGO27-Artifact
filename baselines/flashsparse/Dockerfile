# FlashSparse baseline (FP16, N=256): four SpMM kernels, and the FP16 GCN for Section 6.4.
# Build:  docker build -t cobra-flashsparse .   (one image runs on both H100 and A100)
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG FS_COMMIT=1687646
ENV DEBIAN_FRONTEND=noninteractive TORCH_CUDA_ARCH_LIST="8.0;9.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3 python3-pip python3-dev python-is-python3 ca-certificates build-essential && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir numpy==2.0.2 scipy==1.13.1 pandas==2.3.3 cmake==3.29.3 ninja setuptools wheel

WORKDIR /opt
RUN git clone --recursive https://github.com/ParCIS/FlashSparse.git && cd FlashSparse && \
    git checkout ${FS_COMMIT} && git submodule update --init --recursive
WORKDIR /opt/FlashSparse/FlashSparse
RUN bash compile.sh
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib:${LD_LIBRARY_PATH}
RUN python -c "import torch, FS_SpMM, FS_Block_gpu; print('FlashSparse extensions import')"

# Upstream's SpMM harness, with the COBRA changes: hB.npy as the dense input, sparse
# values of 1, RMSE against the fp32 hC.npy reference, and unrounded times.
RUN mkdir -p /opt/cobra && cp -r /opt/FlashSparse/eva/kernel/spmm /opt/cobra/spmm
COPY harness/ /opt/cobra/spmm/
COPY gnn/ /opt/cobra/gnn/
COPY prepare_npz.py to_csv.py gcn_to_csv.py entrypoint.sh /opt/cobra/
ENTRYPOINT ["bash", "/opt/cobra/entrypoint.sh"]
