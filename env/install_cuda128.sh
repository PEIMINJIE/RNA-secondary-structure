#!/usr/bin/env bash
# 装 CUDA 12.8 的 nvcc 和编译 PyTorch 扩展要用的头文件，装到 /usr/local/cuda-12.8。
# 系统默认的 /usr/local/cuda 不受影响（本机是 13.2）。
#
# 为什么需要：qw35 的 torch 是 2.11.0+cu128。给它编 causal-conv1d、让 tilelang 即时编译，
# nvcc 的主版本都必须是 12（torch 会拒绝 13.x 的 nvcc）。原作者在集群上是 `module load cuda/12.8.1`。
# 集群上直接 module load，然后设 CUDA128_HOME 指过去，不用跑本脚本。
#
# 需要 root，以及 Ubuntu 24.04 + NVIDIA 的 apt 源（没有的话本脚本会自动加 cuda-keyring）。
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

if ! apt-cache policy cuda-nvcc-12-8 2>/dev/null | grep -q 'Candidate: [0-9]'; then
  echo "没有找到 NVIDIA 的 apt 源，先装 cuda-keyring ..."
  tmp=$(mktemp -d)
  wget -q -O "$tmp/cuda-keyring.deb" \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i "$tmp/cuda-keyring.deb"
  apt-get update
fi

apt-get update
apt-get install -y --no-install-recommends \
  cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-cccl-12-8 \
  libcublas-dev-12-8 libcusparse-dev-12-8 libcusolver-dev-12-8 libcurand-dev-12-8 \
  cuda-nvrtc-dev-12-8 cuda-nvtx-12-8 cuda-profiler-api-12-8

/usr/local/cuda-12.8/bin/nvcc --version | tail -n 2
echo "系统默认 /usr/local/cuda -> $(readlink -f /usr/local/cuda)（未改动）"
