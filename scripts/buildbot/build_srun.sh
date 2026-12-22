#! /bin/bash
# About the flags:
#   -X is needed for github cancel to work.
#     Otherwise srun needs two successive ctrl-C / SIGINT to cancel
#   -u was found to enable colors. --pty would also work.
#   --exclude keeps the tests on the nodes where torch.compile (Mighty Mouse) works:
#     ax[03-05]: GTX 1080 GPUs (compute capability 6.1); torch.compile needs >= 7.0.
#     ax[01-02]: Skylake CPUs, ax[03-05]: Broadwell CPUs, ax[11-26]: AMD EPYC CPUs (checked
#     ax[11-19]; ax[20-26] are excluded on the assumption that they are the same).
#       Triton compiles a small C helper with the gcc from `ml gcc/14.1` (see build.sh). That gcc
#       is a spack build for Cascade Lake, and crashes with SIGILL (illegal instruction) on CPUs
#       without AVX-512 VNNI. Only ax[06-10] (Xeon Gold 6230/6248, Cascade Lake) can run it.
#     ax06: has the right CPU, but the tests failed there with CUDA_ERROR_NO_DEVICE (DALI video
#       decoding, "no CUDA-capable device is detected") even with a GPU allocated (2026-12-22).
srun -X -u -t 1:00:00 -c4 --mem=32g --gres=gpu:1 --exclude='ax[01-06,11-26]' buildbot/build.sh $@
