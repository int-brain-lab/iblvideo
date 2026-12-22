#! /bin/bash
# About the flags:
#   -X is needed for github cancel to work.
#     Otherwise srun needs two successive ctrl-C / SIGINT to cancel
#   -u was found to enable colors. --pty would also work.
#   --exclude skips the GTX 1080 nodes: torch.compile (Mighty Mouse) needs compute capability >= 7.0.
srun -X -u -t 1:00:00 -c4 --mem=32g --gres=gpu:1 --exclude='ax[03-05]' buildbot/build.sh $@
