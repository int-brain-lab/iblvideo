#! /bin/bash
# Check which axon nodes can run the iblvideo tests, using the same environment as build.sh.
#
# Usage (from a login node):
#     bash check_nodes.sh <test video.mp4> [node ...]
#
# With no nodes given, every node in `sinfo` is checked. For each node one line is printed:
#     <node>  gpu=<name>  driver=<version>  gcc=OK|FAIL  torch=OK|FAIL  dali=OK|FAIL  [errors]
# where
#     gcc    compiles a C file with the gcc from `ml gcc/14.1` (Triton does this for torch.compile;
#            fails with SIGILL on CPUs without AVX-512 VNNI)
#     torch  runs a matmul on the GPU
#     dali   decodes frames with DALI's GPU video reader (fails with CUDA_ERROR_NO_DEVICE on
#            some nodes)
# A node is usable if all three are OK.
#
# Nodes that cannot give a GPU within 60 seconds are reported as BUSY, not as failures.

CONDA_ENV=iblvideo_build

if [ "$1" == "--on-node" ]; then
    # runs on the compute node, inside srun
    VIDEO=$2
    if [ -z "$SKIP_ENV" ]; then
        source ~/.bashrc
        ml Miniforge-24.7.1-2
        conda activate $CONDA_ENV
        ml gcc/14.1
        export LD_PRELOAD=/home/$(whoami)/.conda/envs/$CONDA_ENV/lib/libstdc++.so.6
    fi

    GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1 | head -1)
    GPU_NAME=$(echo "$GPU" | cut -d, -f1 | xargs)
    DRIVER=$(echo "$GPU" | cut -d, -f2 | xargs)

    if echo 'int main(){return 0;}' | gcc -x c - -O3 -o /dev/null 2> /dev/null; then
        GCC=OK
    else
        GCC="FAIL(exit $?)"
    fi

    PY_OUT=$(VIDEO=$VIDEO python - 2>&1 << 'EOF'
import os
import torch

try:
    x = torch.randn(64, 64, device='cuda')
    (x @ x).sum().item()
    print('torch=OK')
except Exception as e:
    print(f'torch=FAIL({str(e).splitlines()[0][:80]})')

try:
    from nvidia.dali import fn, pipeline_def

    @pipeline_def(batch_size=1, num_threads=2, device_id=0)
    def pipe():
        return fn.readers.video(
            device='gpu', filenames=[os.environ['VIDEO']], sequence_length=4, name='reader',
        )

    p = pipe()
    p.build()
    p.run()
    print('dali=OK')
except Exception as e:
    lines = str(e).strip().splitlines()
    msg = next((x for x in lines if 'CUDA' in x or 'Unable' in x), lines[-1])
    print(f'dali=FAIL({msg[:80]})')
EOF
    )
    TORCH=$(echo "$PY_OUT" | grep -o "^torch=.*" | head -1)
    DALI=$(echo "$PY_OUT" | grep -o "^dali=.*" | head -1)
    echo "$(hostname)  gpu=$GPU_NAME  driver=$DRIVER  gcc=$GCC  ${TORCH:-torch=FAIL(no output)}  ${DALI:-dali=FAIL(no output)}"
    exit 0
fi

VIDEO=$(realpath "$1")
shift
NODES="$@"
if [ -z "$NODES" ]; then
    NODES=$(sinfo -hN -o "%N" | sort -u)
fi

for node in $NODES; do
    OUT=$(srun -w "$node" -N1 -n1 -c2 --mem=4g -t 5 --gres=gpu:1 --immediate=60 \
        bash "$(realpath "$0")" --on-node "$VIDEO" 2>&1 | tail -1)
    if [ -z "$OUT" ] || [[ "$OUT" == *"srun:"* ]]; then
        echo "$node  BUSY or unavailable: $OUT"
    else
        echo "$OUT"
    fi
done
