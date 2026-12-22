#! /bin/bash
# About the flags:
#   -X is needed for github cancel to work.
#     Otherwise srun needs two successive ctrl-C / SIGINT to cancel
#   -u was found to enable colors. --pty would also work.
#   --exclude keeps the tests on nodes where they can run (checked with check_nodes.sh):
#     ax[03-05]: GTX 1080 GPUs (compute capability 6.1); torch.compile needs >= 7.0.
#     ax[06-07,09-10]: RTX 2080 Ti GPUs; DALI's GPU video reader fails there with
#       CUDA_ERROR_NO_DEVICE ("no CUDA-capable device is detected"), which breaks the LP tests
#       and the MM tests (2026-12-22).
#     ax[01-02]: in check_nodes.sh gcc aborted (exit 134) and python printed nothing (cause not
#       investigated).
#   the AMD nodes ax[11-26] are not excluded: the gcc crash on them (SIGILL) is avoided by
#   setting CC in build.sh.
srun -X -u -t 1:00:00 -c4 --mem=32g --gres=gpu:1 --exclude='ax[01-07,09-10]' buildbot/build.sh $@
