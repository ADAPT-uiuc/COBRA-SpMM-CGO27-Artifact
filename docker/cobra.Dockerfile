# COBRA image: COBRA's kernels, tuner, calibration and Louvain reordering, the cuSPARSE
# baseline, and the scripts that run them. nvcc 13.0.88 / cuSPARSE 12.6.3, as in the paper's runs.
# Build (from the repository root):
#   docker build -f docker/cobra.Dockerfile -t cobra .                      # H100 (sm_90a)
#   docker build -f docker/cobra.Dockerfile -t cobra \
#       --build-arg COBRA_ARCH=80 --build-arg GPU_TAG=a100 .                # A100 (sm_80)
# scripts/run_all.sh picks these from the GPU it finds. GPU_TAG selects configs/<tag>/ and
# expected/<tag>/.
# Run (matrices at /data, Louvain orderings at /data/louvain, results at /results):
#   docker run --rm --gpus all -v <dataset>:/data:ro -v <out>:/results cobra scripts/run_smoke.sh
FROM nvidia/cuda:13.0.1-devel-ubuntu22.04

ARG COBRA_ARCH=90a
ARG GPU_TAG=h100nvl
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip time && \
    rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir cmake==3.29.3 numpy==1.26.4 \
        matplotlib==3.9.2 pandas==2.2.2 seaborn==0.13.2

COPY cobra /opt/cobra/src
RUN cmake -S /opt/cobra/src -B /opt/cobra/build -DCOBRA_ARCH=${COBRA_ARCH} && \
    cmake --build /opt/cobra/build -j"$(nproc)"

COPY configs /opt/cobra/configs
COPY scripts /opt/cobra/scripts
COPY expected /opt/cobra/expected
WORKDIR /opt/cobra
ENV GPU_TAG=${GPU_TAG} \
    BUILD_DIR=/opt/cobra/build \
    COBRA_CALIB=/opt/cobra/configs/${GPU_TAG}/cobra_calib.conf \
    DATA_DIR=/data OUT_DIR=/results
CMD ["bash", "scripts/run_smoke.sh"]
