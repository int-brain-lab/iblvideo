"""Tests for the pose_lp module."""

import gc
import multiprocessing
import shutil

import numpy as np
import pandas as pd
import torch

from iblvideo.pose_lp import lightning_pose
from iblvideo.weights import download_lp_models
from tests.download_test_data import _download_lp_test_data

# batch size depends on GPU memory and changes predictions slightly, so use the same one everywhere
GPU_MEM_GB = 8.0


# predictions must be closer to the reference than these
# the left video has twice the resolution of the right one, so it gets twice the pixel tolerance
TOL_PIXELS = {'left': 2.0, 'right': 1.0, 'body': 1.0}
TOL_LIKELIHOOD = 0.05


def _find_mismatches(
    out: pd.DataFrame,
    ctrl: pd.DataFrame,
    tol_pixels: float,
) -> list[str]:
    """Describe the columns where predictions differ from the reference beyond tolerance.

    Only frames where the reference likelihood of a keypoint is at least 0.9 are compared. The
    last two frames are skipped; these can change with video length and batch size when using
    context models.

    Args:
        out: predictions from the current run
        ctrl: reference predictions
        tol_pixels: x and y values must differ by less than this

    Returns:
        one description per failing column; empty if all values are within tolerance
    """
    mismatches = []
    targets = [c.removesuffix('_likelihood') for c in ctrl.columns if c.endswith('_likelihood')]
    for target in targets:
        idx_compare = np.flatnonzero(ctrl[f'{target}_likelihood'].iloc[:-2] >= 0.9)
        for coord, tol in [('x', tol_pixels), ('y', tol_pixels), ('likelihood', TOL_LIKELIHOOD)]:
            col = f'{target}_{coord}'
            values_out = out[col].to_numpy()[idx_compare]
            values_ctrl = ctrl[col].to_numpy()[idx_compare]
            diff = np.abs(values_out - values_ctrl)
            # written this way so that nan predictions also count as failures
            idx_bad = np.flatnonzero(~(diff < tol))
            if idx_bad.size == 0:
                continue
            idx_worst = idx_bad[np.argmax(diff[idx_bad])]
            mismatches.append(
                f'{col}: {idx_bad.size}/{idx_compare.size} frames differ by >= {tol}; '
                f'worst is frame {idx_compare[idx_worst]} '
                f'(reference {values_ctrl[idx_worst]:.3f}, output {values_out[idx_worst]:.3f})'
            )
    return mismatches


def _run_test_in_process(cam: str) -> None:
    """Run tests in different processes to better handle GPU memory management."""
    try:
        _test_lightning_pose(cam=cam)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _test_lightning_pose(cam: str) -> None:
    """Test Lightning Pose estimation pipeline for a given camera.

    Args:
        cam: camera name; 'left', 'right', or 'body'
    """
    test_data = _download_lp_test_data()
    ckpts_path = download_lp_models()

    mp4_file = test_data.joinpath('input', f'_iblrig_{cam}Camera.raw.mp4')
    tmp_dir = test_data.joinpath('input', f'lp_tmp_iblrig_{cam}Camera.raw')

    out_file = lightning_pose(
        mp4_file=str(mp4_file),
        ckpts_path=ckpts_path,
        force=True,
        gpu_mem_gb=GPU_MEM_GB,
    )
    assert out_file
    assert (tmp_dir.is_dir() is False)

    out_pqt = pd.read_parquet(out_file)
    ctrl_pqt = pd.read_parquet(
        test_data.joinpath('output', f'_ibl_{cam}Camera.lightningPose.pqt')
    )

    # make sure all keypoints/columns exist in output
    cols_to_compare = ('_x', '_y', '_likelihood')
    ctrl_columns = ctrl_pqt.columns[ctrl_pqt.columns.str.endswith(cols_to_compare)]
    out_columns = out_pqt.columns[out_pqt.columns.str.endswith(cols_to_compare)]
    assert np.all(out_columns == ctrl_columns), f'{out_columns}\n\n{ctrl_columns}'

    mismatches = _find_mismatches(out_pqt, ctrl_pqt, tol_pixels=TOL_PIXELS[cam])
    if mismatches:
        failed_file = test_data.joinpath(f'_ibl_{cam}Camera.lightningPose.failed.pqt')
        out_pqt.to_parquet(failed_file)
        report = '\n'.join(mismatches)
        raise AssertionError(
            f'{cam} camera predictions differ from reference:\n{report}\n'
            f'output saved to {failed_file}'
        )

    alf_path = test_data.joinpath('alf')
    shutil.rmtree(str(alf_path))


def test_lightning_pose_left() -> None:
    """Test Lightning Pose pipeline on left camera video."""
    process = multiprocessing.Process(target=_run_test_in_process, args=('left',))
    process.start()
    process.join()
    assert process.exitcode == 0, \
        f'Left camera test failed in subprocess (exitcode {process.exitcode})'


def test_lightning_pose_right() -> None:
    """Test Lightning Pose pipeline on right camera video."""
    process = multiprocessing.Process(target=_run_test_in_process, args=('right',))
    process.start()
    process.join()
    assert process.exitcode == 0, \
        f'Right camera test failed in subprocess (exitcode {process.exitcode})'


def test_lightning_pose_body() -> None:
    """Test Lightning Pose pipeline on body camera video."""
    process = multiprocessing.Process(target=_run_test_in_process, args=('body',))
    process.start()
    process.join()
    assert process.exitcode == 0, \
        f'Body camera test failed in subprocess (exitcode {process.exitcode})'
