# SSpMM baseline (FP16 in, FP32 accumulate and out, N=256, vector length 8).
# Build:  docker build --build-arg ARCH=hopper -t cobra-sspmm .   (ARCH=ampere on A100)
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ARG ARCH=hopper
ARG SSPMM_COMMIT=6b7fec5
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3 python3-pip python-is-python3 ca-certificates make && \
    rm -rf /var/lib/apt/lists/* && \
    pip3 install --no-cache-dir numpy==1.26.4 scipy==1.13.1 matplotlib==3.8.4

WORKDIR /opt
COPY sspmm_eval.patch /opt/cobra/
RUN git clone https://github.com/xuezy-mmi/SSpMM.git && cd SSpMM && \
    git checkout ${SSPMM_COMMIT} && git apply /opt/cobra/sspmm_eval.patch

# Upstream has no Hopper Makefile; derive one from the Ada one, as in UPSTREAM_NOTES.md.
WORKDIR /opt/SSpMM/SSpMM
RUN mkdir -p bin out data && \
    if [ "$ARCH" = hopper ]; then \
        cp Makefile_ada Makefile_hopper && \
        sed -i "s|^NVCC = .*|NVCC = /usr/local/cuda/bin/nvcc|; s|sm_89|sm_90|; s|ada|hopper|g" Makefile_hopper; \
    else \
        sed -i "s|^NVCC = .*|NVCC = /usr/local/cuda/bin/nvcc|" Makefile_${ARCH}; \
    fi && \
    make -f Makefile_${ARCH} tspmm_test sspmm_test

COPY prepare_inputs.py run_eval.sh compute_rmse.py to_csv.py entrypoint.sh /opt/cobra/
ENV ARCH=${ARCH}
# run_all.sh runs the image as the calling user (--user), not root: run_eval.sh creates ../benchmark, ./data and eval_single.txt under /opt/SSpMM.
RUN chmod -R a+rwX /opt/SSpMM /opt/cobra
ENTRYPOINT ["bash", "/opt/cobra/entrypoint.sh"]
