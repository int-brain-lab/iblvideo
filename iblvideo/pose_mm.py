"""Pipeline to run an ensemble of Mighty Mouse pose networks on a single IBL side video."""

import gc
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning_pose.api import Model

from iblvideo.pose_lp import _create_labeled_video
from iblvideo.weights import download_mm_models

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger('ibllib')

# frames per batch; fixed so that predictions do not depend on the GPU
BATCH_SIZE = 16


def _run_network(
    mp4_file: Path,
    model_path: Path,
    out_dir: Path,
    force: bool = False,
    compile_model: bool = True,
) -> Path:
    """Step 1: run a single Mighty Mouse network on the full video frames.

    Args:
        mp4_file: path to video
        model_path: path to model directory
        out_dir: directory to store the predictions of this network
        force: whether to overwrite existing predictions
        compile_model: whether to compile the model with `torch.compile` after loading it

    Returns:
        path to CSV file with predictions
    """
    action = f'Inference for {model_path.name} network on {mp4_file.name}'
    file_out = next(out_dir.glob('*.csv'), None)
    if file_out and not force:
        _logger.info(f'STEP 01: {action} exists, not computing')
        return file_out

    _logger.info(f'STEP 01: START {action}')
    model = Model.from_dir(model_path, output_dir=out_dir, precision='fp16')
    if compile_model:
        model.compile()  # after the weights are loaded
    model.config.cfg.dali.base.predict.sequence_length = BATCH_SIZE
    model.predict_on_video_file(
        video_file=mp4_file,
        output_dir=out_dir,
        compute_metrics=False,
        reader='dali',
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    _logger.info(f'STEP 01: END {action}')

    return next(out_dir.glob('*.csv'))


def _ensemble_predictions(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine the predictions of multiple networks.

    Args:
        preds: one dataframe per network, with three column levels (scorer, keypoint, coordinate)
            as output by Lightning Pose

    Returns:
        dataframe with columns `{keypoint}_x` and `{keypoint}_y` (ensemble median),
        `{keypoint}_likelihood` (ensemble median), and `{keypoint}_x_ens_var` and
        `{keypoint}_y_ens_var` (ensemble variance); all columns are float32
    """
    keypoints = preds[0].columns.get_level_values(1).unique()
    scorer = preds[0].columns[0][0]
    data = {}
    for keypoint in keypoints:
        values = {
            coord: np.stack([df[(scorer, keypoint, coord)].to_numpy() for df in preds])
            for coord in ['x', 'y', 'likelihood']
        }
        for coord in ['x', 'y', 'likelihood']:
            data[f'{keypoint}_{coord}'] = np.median(values[coord], axis=0)
        for coord in ['x', 'y']:
            data[f'{keypoint}_{coord}_ens_var'] = np.var(values[coord], axis=0)

    return pd.DataFrame(data).astype(np.float32)


def mighty_mouse(
    mp4_file: str | Path,
    ckpts_path: Path | None = None,
    force: bool = False,
    create_labels: bool = False,
    remove_files: bool = True,
    compile_model: bool = True,
) -> Path:
    """Analyse a leftCamera or rightCamera video with an ensemble of Mighty Mouse networks.

    Every network is run on the full video frames (no cropping or flipping), and the predictions
    are combined across networks. Keypoint names are anatomical: left and right refer to the
    sides of the animal.

    Args:
        mp4_file: video file to run
        ckpts_path: path to folder with one `mm-seed-*` model directory per network
        force: whether to overwrite existing intermediate files
        create_labels: whether to create labeled videos for debugging
        remove_files: if True remove temp files, if False leave them (for debugging)
        compile_model: whether to compile the networks with `torch.compile`; needs a GPU with
            CUDA compute capability >= 7.0 and torch >= 2.7, and gives slightly different outputs

    Returns:
        path to the ALF parquet file

    Raises:
        NotImplementedError: if the video is not from the left or right camera
        FileNotFoundError: if there are no networks in `ckpts_path`
    """
    mp4_file = Path(mp4_file)  # e.g. '_iblrig_leftCamera.raw.mp4'
    file_label = mp4_file.stem.split('.')[0].split('_')[-1]  # e.g. 'leftCamera'
    if file_label not in ['leftCamera', 'rightCamera']:
        raise NotImplementedError(f'Mighty Mouse only runs on side videos, not {mp4_file.name}')

    if ckpts_path is None:
        ckpts_path = download_mm_models()
    model_paths = sorted(Path(ckpts_path).glob('mm-seed-*'))
    if not model_paths:
        raise FileNotFoundError(f'No mm-seed-* model directories found in {ckpts_path}')

    # create a directory for temporary files
    tdir = mp4_file.parent.joinpath(f'mm_tmp_iblrig_{file_label}.raw')
    tdir.mkdir(exist_ok=True)

    # step 1: run each network
    preds = []
    for model_path in model_paths:
        csv_file = _run_network(
            mp4_file=mp4_file,
            model_path=model_path,
            out_dir=tdir.joinpath(model_path.name),
            force=force,
            compile_model=compile_model,
        )
        preds.append(pd.read_csv(csv_file, header=[0, 1, 2], index_col=0))

    # step 2: ensemble and save ALF file
    alf_path = tdir.parent.parent.joinpath('alf')
    alf_path.mkdir(exist_ok=True, parents=True)
    file_alf = alf_path.joinpath(f'_ibl_{file_label}.mightyMouse.pqt')
    _ensemble_predictions(preds).to_parquet(file_alf)

    if create_labels:
        _create_labeled_video(
            mp4_file=mp4_file,
            preds_file=file_alf,
            dotsize=4 if file_label == 'leftCamera' else 2,
        )

    if remove_files:
        shutil.rmtree(tdir)

    return file_alf
