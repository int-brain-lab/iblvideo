# IBL video processing pipeline

This README details how to set up an environment that uses
[Lightning Pose](https://github.com/paninski-lab/lightning-pose) and
[Mighty Mouse](https://lightning-pose.readthedocs.io/en/latest/source/mighty_mouse.html)
for pose estimation, and [Lightning Action](https://github.com/paninski-lab/lightning-action)
for action segmentation.
If you would like to contribute to this project, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Video acquisition in IBL

Mice are filmed in training rigs and recording rigs. In training rigs there is only one side camera recording at full resolution (1280x1024) and 30 Hz. In the recording rigs, there are three cameras, one called 'left' at full resolution 1280x1024 and 60 Hz filming the mouse from one side, one called 'right' at half resolution (640x512) and 150 Hz filming the mouse symmetrically from the other side, and one called 'body' filming the trunk of the mouse from above.

Find more details in the [video white paper](https://figshare.com/articles/online_resource/Video_hardware_and_software_for_the_International_Brain_Laboratory/19694452).   

## Feature-tracking using LP

LP is used for markerless tracking of animal parts in these videos, returning for each frame x,y coordinates in px for each point and a likelihood (how certain was the network to have found that point in a specific frame). For each side video we track the following points: `'pupil_top_r'`, `'pupil_right_r'`, `'pupil_bottom_r'`, `'pupil_left_r'`, `'nose_tip'`, `'tongue_end_r'`, `'tongue_end_l'`, `'paw_r'`, `'paw_l'`

The following is an example frame from camera 'left'. Camera 'right' is flipped for labelling such that the frame looks the same as for the 'left' camera and the same LP network can be applied. Hence 'paw_r' for each camera is the paw that is closer to the camera, respectively. I.e. seen on the right side in the example frame. Analogously for other right (\_r) left (\_l) suffixes. The green rectangle indicates the whisker pad region, for which motion energy is computed. We further compute motion energy for the complete mouse body seen from the body camera.

<img src="https://github.com/int-brain-lab/iblvideo/blob/master/_static/side_view2.png" width="50%" height="50%">

In addition, we track the `'tail_start'` in the body videos:

<img src="https://github.com/int-brain-lab/iblvideo/blob/master/_static/body_view.png" width="50%" height="50%">

## Installation

### Standalone / development

Use this if you want to run or develop iblvideo outside the IBL data pipeline.
iblvideo must be installed on a Linux machine, or a Windows machine via WSL.

Install ffmpeg:
```bash
sudo apt-get install ffmpeg
```

Create and activate a conda environment:
```bash
conda create -n iblvideo python=3.10
conda activate iblvideo
```

Clone the repo and install all dependencies:
```bash
git clone https://github.com/int-brain-lab/iblvideo.git
cd iblvideo
pip install -e ".[dev,action,pose]"
```

One-time setup to connect to the public IBL database for downloading model weights:
```bash
python - <<'EOF'
from one.api import ONE
ONE.setup(base_url='https://openalyx.internationalbrainlab.org', silent=True)
one = ONE(password='international', silent=True)
EOF
```

Verify the install:
```bash
python -c 'import iblvideo'
```

Run the tests:
```bash
pytest tests/
```
The tests download sample session data through a plain `ONE()` client (no `base_url` passed), so
they use whichever Alyx database you set up above as your default — the public IBL database in
this standalone flow.

### IBL server (pipeline integration)

Use this when deploying on an IBL acquisition or analysis server where iblvideo is invoked by
the larger pipeline infrastructure. Separate environments are required because LP and LA are
called as independent subprocesses.

#### Pre-requisites

Install the local server as per [this instruction](https://docs.google.com/document/d/1NYVlVD8OkwRYUaPeHo3ZFPuwpv_E5zgUVjLsV0V5Ko4).

Install CUDA 11.8 libraries as documented [here](https://docs.google.com/document/d/1UyXUOx21mwrpBtCcS51avnikmyCPCzXEtTRaTetH-Mo/edit#heading=h.39mk45fhbn1l).

Install Python 3.10:
```bash
sudo apt update -y
sudo apt install software-properties-common -y
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update -y
sudo apt install python3.10 python3.10-dev python3.10-distutils python3.10-venv -y
```

#### Lightning Pose environment

```bash
mkdir -p ~/Documents/PYTHON/envs
cd ~/Documents/PYTHON/envs
python3.10 -m venv litpose
source ~/Documents/PYTHON/envs/litpose/bin/activate

git clone https://github.com/int-brain-lab/iblvideo.git
cd iblvideo
pip install -e ".[pose]"
```

Add an alias to `~/.bashrc` for easy activation with the correct CUDA paths:
```bash
alias litpose='export CUDA_VERSION=11.8; export PATH=/usr/local/cuda-"$CUDA_VERSION"/bin:$PATH; export LD_LIBRARY_PATH=/usr/local/cuda-"$CUDA_VERSION"/lib64:/usr/local/cuda-"$CUDA_VERSION"/extras/CUPTI/lib64:$LD_LIBRARY_PATH; source ~/Documents/PYTHON/envs/litpose/bin/activate'
```

Run the tests:
```bash
pytest tests/test_pose_lp.py
```

#### Lightning Action environment

```bash
mkdir -p ~/Documents/PYTHON/envs
cd ~/Documents/PYTHON/envs
python3.10 -m venv litaction
source ~/Documents/PYTHON/envs/litaction/bin/activate

cd iblvideo
pip install -e ".[action]"
```

Run the tests:
```bash
pytest tests/test_segmentation_la.py
```

## Usage

### Running LP on a single video

```python
from iblvideo import download_lp_models, lightning_pose

path_models = download_lp_models()
output = lightning_pose("path/to/video.mp4", ckpts_path=path_models)
```

### Running Mighty Mouse on a single video

Mighty Mouse runs on the left and right cameras and needs the `pose` extra. It saves the ensemble
median position and likelihood, and the ensemble variance of the position, for 42 keypoints in
`alf/_ibl_<camera>.mightyMouse.pqt`. Left and right in keypoint names refer to the animal's sides.

The networks run in fp16 and are compiled with `torch.compile` by default. Compilation needs a GPU
with CUDA compute capability 7.0 or newer (e.g. RTX 2080, T4, A40; not GTX 1080), torch 2.7 or
newer (it fails with torch 2.6), and `orjson` (included in the `pose` extra). Pass
`compile_model=False` to `mighty_mouse` to run without it; results change slightly.

```python
from iblvideo import download_mm_models, mighty_mouse

path_models = download_mm_models()
output = mighty_mouse("path/to/video.mp4", ckpts_path=path_models)
```

### Running LA on a single video

```python
from iblvideo import download_la_models, lightning_action

path_models = download_la_models()
output = lightning_action(
    pose_file="path/to/pose.pqt",
    pose_timestamp_file="path/to/pose_timestamps.npy",
    wheel_file="path/to/wheel.npy",
    wheel_timestamp_file="path/to/wheel_timestamps.npy",
    ckpts_path=path_models,
)
```

### Batch processing many sessions on Lightning AI

See [scripts/lightning/README.md](scripts/lightning/README.md) for setting up and running the LP /
Post-LP pipeline over many sessions on a Lightning AI Studio.
