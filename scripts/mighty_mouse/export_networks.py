"""Package trained Mighty Mouse networks into the format used by iblvideo.

Each network is exported to `model.safetensors`, `config.yaml` and `backbone_config.json`. The
backbone config lets the model be built without downloading the gated DINOv3 weights from
HuggingFace; this script itself does need access to them.

Networks trained on a development branch of Lightning Pose describe their nonlinear head with
`model.head_hidden_channels`, which released versions ignore; the exported config is updated to
use `model.head: heatmap_cnn_nonlinear` instead.

Usage:
    python scripts/mighty_mouse/export_networks.py <training_dir> <output_dir>
"""

import argparse
import shutil
from pathlib import Path

from lightning_pose.models.backbones.factory import get_backbone_config
from lightning_pose.models.checkpoint import export_safetensors, resolve
from omegaconf import DictConfig, OmegaConf

# width of the hidden layer of `heatmap_cnn_nonlinear`, which cannot be set from the config
HEAD_HIDDEN_CHANNELS = 256


def _update_head_config(cfg: DictConfig) -> None:
    """Translate the development-branch head option into its released equivalent.

    Args:
        cfg: model config, modified in place

    Raises:
        ValueError: if the head has a width that released Lightning Pose cannot build
    """
    hidden_channels = cfg.model.pop('head_hidden_channels', None)
    if hidden_channels is None:
        return
    if hidden_channels != HEAD_HIDDEN_CHANNELS:
        raise ValueError(f'unsupported model.head_hidden_channels: {hidden_channels}')
    cfg.model.head = 'heatmap_cnn_nonlinear'


def export_networks(training_dir: Path, output_dir: Path) -> None:
    """Export every `mm-seed-*` network in a directory and zip the results.

    Args:
        training_dir: directory with one Lightning Pose training output per `mm-seed-*` folder
        output_dir: directory to create, e.g. `networks_v1.0`; also zipped to `<output_dir>.zip`

    Raises:
        FileNotFoundError: if there are no networks, or a network has no checkpoint
    """
    model_dirs = sorted(training_dir.glob('mm-seed-*'))
    if not model_dirs:
        raise FileNotFoundError(f'No mm-seed-* directories found in {training_dir}')

    for model_dir in model_dirs:
        cfg = OmegaConf.load(model_dir / 'config.yaml')
        ckpt_file = resolve(model_dir, cfg.model.model_name)
        if ckpt_file is None:
            raise FileNotFoundError(f'No checkpoint found in {model_dir}')
        export_safetensors(
            ckpt_path=ckpt_file,
            config_path=model_dir / 'config.yaml',
            out_dir=output_dir / model_dir.name,
            backbone_config=get_backbone_config(
                cfg.model.backbone,
                image_size=cfg.data.image_resize_dims.height,
            ),
        )
        _update_head_config(cfg)
        OmegaConf.save(cfg, output_dir / model_dir.name / 'config.yaml')
        # safetensors are written readable by the owner only
        (output_dir / model_dir.name / 'model.safetensors').chmod(0o644)
        print(f'exported {ckpt_file} to {output_dir / model_dir.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('training_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    export_networks(args.training_dir, args.output_dir)
    archive = args.output_dir.parent / f'{args.output_dir.name}.zip'
    shutil.make_archive(
        str(archive.with_suffix('')), 'zip', args.output_dir.parent, args.output_dir.name,
    )
    print(f'wrote {archive}')
