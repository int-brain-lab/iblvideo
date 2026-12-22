"""Tests for the pose_mm module."""

import multiprocessing
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from iblvideo import download_mm_models, mighty_mouse
from iblvideo.pose_mm import _ensemble_predictions
from tests.download_test_data import _download_mm_test_data

# predictions must be closer to the reference than these
# the left video has twice the resolution of the right one, so it gets twice the pixel tolerance
TOL_PIXELS = {'left': 2.0, 'right': 1.0}
# set IBLVIDEO_NO_COMPILE to skip torch.compile, e.g. on machines with an old torch or GPU
COMPILE_MODEL = not os.environ.get('IBLVIDEO_NO_COMPILE')
# the references were made with compilation; without it likelihoods differ a little more
TOL_LIKELIHOOD = 0.05 if COMPILE_MODEL else 0.1


def _make_preds(x: float, y: float, likelihood: float) -> pd.DataFrame:
    """Build a one-frame, one-keypoint dataframe in the Lightning Pose output format."""
    columns = pd.MultiIndex.from_product(
        [['heatmap_tracker'], ['nose_tip'], ['x', 'y', 'likelihood']],
        names=['scorer', 'bodyparts', 'coords'],
    )
    return pd.DataFrame([[x, y, likelihood]], columns=columns)


class TestEnsemblePredictions:
    """Test the function _ensemble_predictions."""

    def test_ensemble_predictions_statistics(self) -> None:
        preds = [_make_preds(1, 10, 0.1), _make_preds(2, 10, 0.9), _make_preds(6, 10, 0.5)]
        out = _ensemble_predictions(preds)
        assert list(out.columns) == [
            'nose_tip_x',
            'nose_tip_y',
            'nose_tip_likelihood',
            'nose_tip_x_ens_var',
            'nose_tip_y_ens_var',
        ]
        np.testing.assert_allclose(out.iloc[0], [2, 10, 0.5, 14 / 3, 0], rtol=1e-6)
        assert (out.dtypes == np.float32).all()


class TestMightyMouse:
    """Test the function mighty_mouse."""

    def test_mighty_mouse_body_camera_raises(self, tmp_path) -> None:
        with pytest.raises(NotImplementedError):
            mighty_mouse(tmp_path / '_iblrig_bodyCamera.raw.mp4', ckpts_path=tmp_path)

    def test_mighty_mouse_missing_networks_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            mighty_mouse(tmp_path / '_iblrig_leftCamera.raw.mp4', ckpts_path=tmp_path)

    @pytest.mark.parametrize('cam', ['left', 'right'])
    def test_mighty_mouse_pipeline(self, cam: str) -> None:
        # run in a subprocess to release all GPU memory afterwards
        process = multiprocessing.get_context('spawn').Process(target=_run_pipeline, args=(cam,))
        process.start()
        process.join()
        assert process.exitcode == 0, \
            f'{cam} camera test failed in subprocess (exitcode {process.exitcode})'


def _run_pipeline(cam: str) -> None:
    """Compare the Mighty Mouse pipeline output with a reference.

    Args:
        cam: camera name; 'left' or 'right'
    """
    test_data = _download_mm_test_data()
    mp4_file = test_data.joinpath('input', f'_iblrig_{cam}Camera.raw.mp4')

    out_file = mighty_mouse(
        mp4_file,
        ckpts_path=download_mm_models(),
        force=True,
        compile_model=COMPILE_MODEL,
    )
    assert not mp4_file.parent.joinpath(f'mm_tmp_iblrig_{cam}Camera.raw').exists()

    out = pd.read_parquet(out_file)
    ctrl = pd.read_parquet(test_data.joinpath('output', out_file.name))
    assert list(out.columns) == list(ctrl.columns)
    assert len(out) == len(ctrl)

    # only compare frames where the reference is confident
    for col in ctrl.columns[ctrl.columns.str.endswith('_likelihood')]:
        target = col.removesuffix('_likelihood')
        idx = ctrl[col].to_numpy() >= 0.9
        for coord, tol in [('x', TOL_PIXELS[cam]), ('y', TOL_PIXELS[cam])]:
            name = f'{target}_{coord}'
            np.testing.assert_allclose(out[name][idx], ctrl[name][idx], atol=tol, err_msg=name)
        np.testing.assert_allclose(out[col][idx], ctrl[col][idx], atol=TOL_LIKELIHOOD)

    shutil.rmtree(out_file.parent)
