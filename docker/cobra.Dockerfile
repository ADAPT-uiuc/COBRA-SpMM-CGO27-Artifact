# COBRA image: COBRA's kernels, tuner, calibration and Louvain reordering, the cuSPARSE
# baseline, and the scripts that run them. nvcc 13.0.88 / cuSPARSE 12.6.3, as in the paper's runs.
# Build (from the repository root):
#   docker build -f docker/cobra.Dockerfile -t cobra .                      # H100 (sm_90a)
# Run (matrices at /data, Louvain orderings at /data/louvain, results at /results):
#   docker run --rm --gpus all -v <dataset>:/data:ro -v <out>:/results cobra scripts/run_smoke.sh
FROM nvidia/cuda:13.0.1-devel-ubuntu22.04

ARG COBRA_ARCH=90a
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip time && \
    rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir cmake==3.29.3 numpy==1.26.4 \
        matplotlib==3.9.2 pandas==2.2.2 seaborn==0.13.2

COPY cobra/h100 /opt/cobra/h100
RUN cmake -S /opt/cobra/h100 -B /opt/cobra/h100/build -DCOBRA_ARCH=${COBRA_ARCH} && \
    cmake --build /opt/cobra/h100/build -j"$(nproc)"

COPY configs /opt/cobra/configs
COPY scripts /opt/cobra/scripts
COPY expected /opt/cobra/expected
WORKDIR /opt/cobra
ENV BUILD_DIR=/opt/cobra/h100/build \
    COBRA_CALIB=/opt/cobra/configs/h100nvl/cobra_calib.conf \
    DATA_DIR=/data OUT_DIR=/results
CMD ["bash", "scripts/run_smoke.sh"]
