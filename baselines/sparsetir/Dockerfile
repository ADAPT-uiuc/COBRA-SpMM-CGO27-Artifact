# SparseTIR baseline: TC SpMM (m16n16k16), fp16 in and out, N=256.
# Upstream SparseTIR at 9b3f8436d, which is byte-identical (src/, include/, python/) to the
# copy at ADAPT-uiuc/tla sparse/sparsetir that produced the paper's numbers. The conda
# environment is that copy's exported environment.yml, which also supplies CUDA 11.6.
# libcuda is the environment's stub at build time (TVM searches lib64/stubs, so it is
# linked there); the NVIDIA runtime mounts the real
# driver library into the container when it runs.
# Build:  docker build -t cobra-sparsetir .
FROM ubuntu:22.04

ARG STIR_COMMIT=9b3f8436d
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget git ca-certificates build-essential cmake ninja-build \
        llvm-13-dev libtinfo-dev zlib1g-dev libedit-dev libxml2-dev && \
    rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py39_23.11.0-2-Linux-x86_64.sh -O /tmp/mc.sh && \
    bash /tmp/mc.sh -b -p /opt/conda && rm /tmp/mc.sh
ENV PATH=/opt/conda/bin:${PATH}
COPY environment.yml /tmp/environment.yml
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true; \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true; \
    conda env create -f /tmp/environment.yml -n sparsetir && conda clean -afy
ENV CONDA_PREFIX=/opt/conda/envs/sparsetir
ENV PATH=${CONDA_PREFIX}/bin:${PATH}

WORKDIR /opt
RUN git clone https://github.com/uwsampl/SparseTIR.git && cd SparseTIR && \
    git checkout ${STIR_COMMIT} && git submodule update --init --recursive
WORKDIR /opt/SparseTIR/build
RUN cp ../cmake/config.cmake . && \
    sed -i "s|^set(USE_CUDA OFF)|set(USE_CUDA ON)|; s|^set(USE_LLVM OFF)|set(USE_LLVM /usr/bin/llvm-config-13)|; \
            s|^set(USE_CUDNN OFF)|set(USE_CUDNN ON)|; s|^set(USE_CUBLAS OFF)|set(USE_CUBLAS ON)|" config.cmake && \
    grep -E "^set\(USE_(CUDA|LLVM|CUDNN|CUBLAS) " config.cmake && \
    mkdir -p ${CONDA_PREFIX}/lib64/stubs && \
    ln -sf ${CONDA_PREFIX}/lib/stubs/libcuda.so ${CONDA_PREFIX}/lib64/stubs/libcuda.so && \
    cmake .. -G Ninja -DCUDA_TOOLKIT_ROOT_DIR=${CONDA_PREFIX} && ninja
ENV PYTHONPATH=/opt/SparseTIR/python
# Importing tvm needs the driver, which is only present at run time.
RUN test -f /opt/SparseTIR/build/libtvm.so && test -f /opt/SparseTIR/build/libtvm_runtime.so

# TVM compiles the CUDA it generates with whichever nvcc is first on PATH. The env's CUDA
# 11.6 cannot target sm_90, and CUDA >= 12.8 headers define htanh, which TVM 0.9 also
# emits. CUDA 12.4 reproduces the paper's numbers (Pubmed RMSE identical, time -1.1%).
COPY --from=nvidia/cuda:12.4.1-devel-ubuntu22.04 /usr/local/cuda-12.4 /usr/local/cuda-12.4
ENV PATH=/usr/local/cuda-12.4/bin:${PATH}

COPY spmm_tc_correct.py utils.py to_csv.py entrypoint.sh /opt/cobra/
# run_all.sh runs the image as the calling user (--user), not root: TVM's pickle_memoize writes .pkl_memoize_py3 in the working directory /opt/cobra.
RUN chmod -R a+rwX /opt/cobra
ENTRYPOINT ["bash", "/opt/cobra/entrypoint.sh"]
