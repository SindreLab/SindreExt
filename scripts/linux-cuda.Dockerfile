# Fixed amd64 Ubuntu 22.04 / CUDA 12.8.1 userland; never use the host sysroot.
# Registry may change; the original NVIDIA image tag and digest cannot.
ARG CUDA_REGISTRY=docker.io
FROM ${CUDA_REGISTRY}/nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:6617a625f4090c76c545a0e7d63f2e441718ef9af7f4efe7dd1242a29e289fd7

# Python 3.12 is not the distribution's default on Jammy. Build CPython in
# Jammy from the verified source release rather than copying a newer host Python.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-12 g++-12 make binutils git ca-certificates curl xz-utils pkg-config \
    util-linux procps libssl-dev zlib1g-dev libbz2-dev libffi-dev \
    libreadline-dev libsqlite3-dev liblzma-dev libncursesw5-dev uuid-dev libgdbm-dev \
    libegl1-mesa-dev libgl1-mesa-dev libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    curl --fail --show-error --silent --location --retry 3 \
      https://www.python.org/ftp/python/3.12.16/Python-3.12.16.tar.xz -o /tmp/python.tar.xz; \
    echo 'b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c  /tmp/python.tar.xz' | sha256sum -c -; \
    mkdir /tmp/python-src; tar -xJf /tmp/python.tar.xz -C /tmp/python-src --strip-components=1; \
    cd /tmp/python-src; \
    CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 ./configure --prefix=/opt/sindre-python --enable-shared --with-ensurepip=install; \
    make -j8; make install; \
    echo /opt/sindre-python/lib > /etc/ld.so.conf.d/sindre-python.conf; ldconfig; \
    rm -rf /tmp/python.tar.xz /tmp/python-src; \
    ln -s python3.12 /opt/sindre-python/bin/python

# Only the pinned platform dependencies are shared with the wheel's clean test venv.
ENV PATH="/opt/sindre-python/bin:/usr/local/cuda/bin:${PATH}"
RUN python -m pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu128 \
      'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' \
    && python -m pip install --no-cache-dir numpy trimesh packaging \
    && python -c 'import torch; assert torch.__version__ == "2.7.1+cu128" and torch.version.cuda == "12.8"' \
    && mkdir -p /sindre-project/wheels /workspace/sindre_ext
WORKDIR /workspace/sindre_ext
