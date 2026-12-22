#! /bin/bash
# Setup a SIGINT handler. Not sure why, but this is necessary for SIGINT (Ctrl-C) to cancel this script.
handle_sigint() {
    echo "Caught SIGINT (Ctrl+C). Exiting..."
    exit 130  # Exit with a specific code (128 + signal number)
}
# Trap the SIGINT signal and call the handle_sigint function
trap handle_sigint SIGINT

set -e

USER=int-brain-lab
REPO_NAME=iblvideo

BASE_DIR=/local/$(whoami)/builds
TARGET_DIR=$BASE_DIR/$(date '+%Y_%m_%d-%H_%M_%S')
CONDA_ENV=iblvideo_build

PR_NUMBER="${1:-0}"

echo "Running from $(hostname)"

# Activate environment
echo "Setting up environment..."
source ~/.bashrc
ml Miniforge-24.7.1-2
conda activate $CONDA_ENV
ml gcc/14.1                        # satisfies NumPy >= 2 requirement
# Triton (torch.compile) builds a small C helper with $CC, else the first gcc on PATH. The gcc/14.1
# module is a spack build for Cascade Lake and dies with SIGILL on older or AMD CPUs, so use the
# generic gcc/10.4 build (it builds the helper on ax03, the oldest CPU in the cluster). The system
# gcc 4.8.5 is too old for the helper.
export CC=/share/apps/spack/gcc/10.4/bin/gcc
export LD_PRELOAD=/home/$(whoami)/.conda/envs/$CONDA_ENV/lib/libstdc++.so.6
echo "Active conda environment: $CONDA_ENV"
echo "Python location: $(which python)"
echo "Pip location $(which pip)"

# Remove builds older than 24 hours
find "$BASE_DIR" -maxdepth 1 -type d -mtime +0 -print0 | while IFS= read -r -d $'\0' directory; do
  # Skip the starting directory itself.
  if [[ "$directory" != "$BASE_DIR" ]]; then
      echo "Removing directory: $directory"
      rm -rf "$directory"
  fi
done

# Get the code. For efficiency, init a blank repo and fetch only what we need.
git init "$TARGET_DIR"
cd "$TARGET_DIR"
git remote add upstream "https://github.com/$USER/$REPO_NAME.git"
if [ "$PR_NUMBER" -eq 0 ]; then
  echo "No PR number provided; checking out main."
  git fetch upstream main
  git checkout FETCH_HEAD
else
  git fetch upstream "refs/pull/$PR_NUMBER/merge"
  git checkout FETCH_HEAD
fi

# Install with checks
pip install ".[dev,action,pose]" # Install any new dependencies.
echo "Pip install exit code: $?"
pip show iblvideo
python -c "import iblvideo; print('iblvideo location:', iblvideo.__file__); print('iblvideo import successful')"

# Refresh the cached Alyx token: a rejected token makes ONE prompt for a password, which fails
# in CI. These are the public credentials for openalyx (see README.md).
python -c "
from one.webclient import AlyxClient
client = AlyxClient(base_url='https://openalyx.internationalbrainlab.org', silent=True)
client.authenticate(username='intbrainlab', password='international', cache_token=True)
"

# Run with html reporting (for github actions)
# Note the --basetemp, this puts the temporary pytest files/directories in an Axon path that is cleared daily
mkdir -p -m 777 /local/$(whoami)/pytest-tmp
# The Axon environment has torch 2.6 (no newer wheels for CentOS 7), where torch.compile fails on
# the Mighty Mouse networks, so the tests skip compilation. Run the tests without this variable on
# a machine with torch >= 2.7 and a GPU with compute capability >= 7.0 to cover compilation.
export IBLVIDEO_NO_COMPILE=1
pytest --html=report.html --self-contained-html --basetemp="/local/$(whoami)/pytest-tmp/$(date '+%Y_%m_%d-%H_%M_%S')" tests/
