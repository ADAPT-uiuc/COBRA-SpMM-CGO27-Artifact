# cobra-gala image: GALA's GCN with COBRA's kernels (Section 6.4). Contains the fp32 GALA
# baseline (gala_tile_tir_op_sync) and the GCN with per-layer COBRA error budgets
# (gala_cobra_gcn: bf16, gala_cobra_gcn_fp16: fp16). nvcc 13.0.88 and libtorch 2.11.0+cu130,
# as in the paper's runs. GALA sources: gala/UPSTREAM_COMMIT.
# Build (from the repository root):
#   docker build -f docker/cobra-gala.Dockerfile -t cobra-gala .
FROM nvidia/cuda:13.0.1-devel-ubuntu22.04

ARG COBRA_ARCH=90a
# There is no GPU during `docker build`, so libtorch cannot auto-detect the architecture and
# falls back to a list starting at compute_50, which CUDA 13 rejects. 9.0 makes it emit
# exactly the plain sm_90 gencode that gala/tests/torch_cpp/CMakeLists.txt strips again.
ARG TORCH_CUDA_ARCH_LIST=9.0
ARG LIBTORCH_URL=https://download-r2.pytorch.org/libtorch/cu130/libtorch-shared-with-deps-2.11.0%2Bcu130.zip
ARG LIBTORCH_SHA256=a163eff74ffc1eaf3827e808c8bad3a88338ca68b5733d0974c1cbc9bc033295
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget ca-certificates unzip python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir cmake==3.29.3 numpy==1.26.4
RUN wget -q "$LIBTORCH_URL" -O /tmp/libtorch.zip && \
    echo "$LIBTORCH_SHA256  /tmp/libtorch.zip" | sha256sum -c - && \
    unzip -q /tmp/libtorch.zip -d /opt && rm /tmp/libtorch.zip

COPY gala /opt/cobra/gala
RUN TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} cmake -S /opt/cobra/gala/tests/torch_cpp -B /opt/cobra/gala/build \
        -DCMAKE_PREFIX_PATH=/opt/libtorch -DCOBRA_ARCH=${COBRA_ARCH} && \
    cmake --build /opt/cobra/gala/build -j"$(nproc)"

COPY configs /opt/cobra/configs
COPY scripts /opt/cobra/scripts
WORKDIR /opt/cobra
ENV GALA_BUILD_DIR=/opt/cobra/gala/build DATA_DIR=/data OUT_DIR=/results
