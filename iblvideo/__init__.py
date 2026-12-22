"""iblvideo package for pose estimation and motion energy on IBL behavioral video data."""

__version__ = '3.3.0'     # This is the only place where the version is hard coded, only adapt here

__lp_version__ = 'v2.3'   # versioning for LP weights/test data
__la_version__ = 'v1.2'   # versioning for LA weights/test data
__mm_version__ = 'v14.0'   # versioning for Mighty Mouse weights/test data

import warnings

from iblvideo.motion_energy import motion_energy as motion_energy
from iblvideo.weights import (
    download_la_models as download_la_models,
    download_lp_models as download_lp_models,
    download_mm_models as download_mm_models,
)

try:
    from iblvideo.pose_lp import lightning_pose as lightning_pose
except ImportError:
    warnings.warn(
        'lightning-pose not installed; lightning_pose() unavailable. '
        'Install with pip install -e ".[pose]".'
    )

try:
    from iblvideo.pose_mm import mighty_mouse as mighty_mouse
except ImportError:
    warnings.warn(
        'lightning-pose not installed; mighty_mouse() unavailable. '
        'Install with pip install -e ".[pose]".'
    )

try:
    from iblvideo.segmentation_la import lightning_action as lightning_action
except ImportError:
    warnings.warn(
        'lightning-action not installed; lightning_action() unavailable. '
        'Install with pip install -e ".[action]".'
    )
