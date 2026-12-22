"""
Process a single session with Lightning Pose, Post-LP, Mighty Mouse, Post-MM, Lightning Action, and
Post-LA.

Usage:
    python process_single_session.py <eid> --run_lp --run_post_lp --cameras left right body
    python process_single_session.py <eid> --run_mm --run_post_mm --cameras left right
    python process_single_session.py <eid> --run_la --run_post_la --cameras left right
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

from ibllib.pipes.video_tasks import (
    LightningAction,
    LightningPose,
    MightyMouse,
    PostLightningAction,
    PostLP,
    PostMightyMouse,
)
from one.api import ONE

one = ONE()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Process a single session with Lightning Pose/Action or Mighty Mouse',
    )
    parser.add_argument('eid', type=str, help='Experiment ID to process')
    parser.add_argument('--run_lp', action='store_true', help='Run Lightning Pose')
    parser.add_argument('--run_post_lp', action='store_true', help='Run Post-LP')
    parser.add_argument('--run_mm', action='store_true', help='Run Mighty Mouse')
    parser.add_argument('--run_post_mm', action='store_true', help='Run Post-MM')
    parser.add_argument('--run_la', action='store_true', help='Run Lightning Action')
    parser.add_argument('--run_post_la', action='store_true', help='Run Post-LA')
    parser.add_argument('--worker_id', type=int, help='Worker # (int)', default=-1)
    parser.add_argument('--dry', action='store_true',
                        help='Dry run - will just connect to ONE and exit', default=False)
    parser.add_argument(
        '--cameras',
        nargs='+',
        choices=['left', 'right', 'body'],
        default=['left', 'right', 'body'],
        help='Cameras to process (one or more)',
    )
    return parser.parse_args()


def validate_cameras_for_side_views(cameras: list[str], name: str) -> None:
    """Ensure the body camera is not requested for stages that only support the side cameras.

    Args:
        cameras: camera names requested
        name: name of the stage, for the error message

    Raises:
        ValueError: if 'body' is among the requested cameras
    """
    if 'body' in cameras:
        raise ValueError(f"{name} does not support the 'body' camera; use --cameras left right")


def process_lightning_pose(cameras: list[str], session_path: Path) -> dict[str, str]:
    """Process Lightning Pose for given cameras.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        mapping of camera name to error message, for cameras that failed
    """
    error_task = {}

    for camera in cameras:
        mp4_file = session_path.joinpath(f'raw_video_data/_iblrig_{camera}Camera.raw.mp4')
        task = None
        try:
            print(f'{camera} camera')
            t_beg = time.time()
            task = LightningPose(session_path, cameras=[camera], one=one, location='ec2')
            task.force = True
            task.lpenv = Path('/home/zeus/miniconda3/envs/cloudspace/bin/activate')
            status = task.run(overwrite=False)
            t_end = time.time()
            if status == 0:
                task.register_datasets(force=True)
            else:
                error_task[camera] = 'task.status=-1'
            print(f'Processing time: {((t_end - t_beg) / 3600):.2f} hours\n')
        except Exception:
            error_task[camera] = traceback.format_exc()
        finally:
            if task is not None:
                task.cleanUp()
            mp4_file.unlink(missing_ok=True)

    return error_task


def process_post_lp(cameras: list[str], session_path: Path) -> str | None:
    """Process Post-LP.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        error message if the task failed, otherwise None
    """
    task = None
    try:
        task = PostLP(session_path, cameras=cameras, one=one, location='ec2')
        task.force = True
        status = task.run(overwrite=True, plot_qc=True)
        if status == 0:
            task.register_datasets(force=True)
            return None
        else:
            return 'task.status=-1'
    except Exception:
        return traceback.format_exc()
    finally:
        if task is not None:
            task.cleanUp()


def process_mighty_mouse(cameras: list[str], session_path: Path) -> dict[str, str]:
    """Process Mighty Mouse for given cameras.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        mapping of camera name to error message, for cameras that failed
    """
    error_task = {}

    for camera in cameras:
        mp4_file = session_path.joinpath(f'raw_video_data/_iblrig_{camera}Camera.raw.mp4')
        task = None
        try:
            print(f'{camera} camera')
            t_beg = time.time()
            task = MightyMouse(session_path, cameras=[camera], one=one, location='ec2')
            task.force = True
            task.lpenv = Path('/home/zeus/miniconda3/envs/cloudspace/bin/activate')
            status = task.run(overwrite=False)
            t_end = time.time()
            if status == 0:
                task.register_datasets(force=True)
            else:
                error_task[camera] = 'task.status=-1'
            print(f'Processing time: {((t_end - t_beg) / 3600):.2f} hours\n')
        except Exception:
            error_task[camera] = traceback.format_exc()
        finally:
            if task is not None:
                task.cleanUp()
            mp4_file.unlink(missing_ok=True)

    return error_task


def process_post_mm(cameras: list[str], session_path: Path) -> str | None:
    """Process Post-MM.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        error message if the task failed, otherwise None
    """
    task = None
    try:
        task = PostMightyMouse(session_path, cameras=cameras, one=one, location='ec2')
        task.force = True
        status = task.run(plot_qc=True)
        if status == 0:
            task.register_datasets(force=True)
            return None
        else:
            return 'task.status=-1'
    except Exception:
        return traceback.format_exc()
    finally:
        if task is not None:
            task.cleanUp()


def process_lightning_action(cameras: list[str], session_path: Path) -> dict[str, str]:
    """Process Lightning Action for given cameras.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        mapping of camera name to error message, for cameras that failed
    """
    error_task = {}

    for camera in cameras:
        task = None
        try:
            print(f'{camera} camera')
            t_beg = time.time()
            task = LightningAction(session_path, cameras=[camera], one=one, location='ec2')
            task.force = True
            task.laenv = Path('/home/zeus/miniconda3/envs/cloudspace/bin/activate')
            status = task.run(overwrite=False)
            t_end = time.time()
            if status == 0:
                task.register_datasets(force=True)
            else:
                error_task[camera] = 'task.status=-1'
            print(f'Processing time: {((t_end - t_beg) / 3600):.2f} hours\n')
        except Exception:
            error_task[camera] = traceback.format_exc()
        finally:
            if task is not None:
                task.cleanUp()

    return error_task


def process_post_la(cameras: list[str], session_path: Path) -> str | None:
    """Process Post-LA.

    Args:
        cameras: camera names to process
        session_path: path to the session directory

    Returns:
        error message if the task failed, otherwise None
    """
    task = None
    try:
        task = PostLightningAction(session_path, cameras=cameras, one=one, location='ec2')
        task.force = True
        status = task.run(overwrite=True, plot_qc=True)
        if status == 0:
            task.register_datasets(force=True)
            return None
        else:
            return 'task.status=-1'
    except Exception:
        return traceback.format_exc()
    finally:
        if task is not None:
            task.cleanUp()


def main(args: argparse.Namespace, **kwargs) -> None:
    print(f'ONE Version {ONE.version}')
    print(f'Processing EID: {args.eid}')
    print(f'  Cameras: {args.cameras}')
    print(f'  Run LP: {args.run_lp}')
    print(f'  Run Post-LP: {args.run_post_lp}')
    print(f'  Run MM: {args.run_mm}')
    print(f'  Run Post-MM: {args.run_post_mm}')
    print(f'  Run LA: {args.run_la}')
    print(f'  Run Post-LA: {args.run_post_la}')

    for stage, requested in [
        ('Mighty Mouse', args.run_mm or args.run_post_mm),
        ('Lightning Action', args.run_la or args.run_post_la),
    ]:
        if requested:
            try:
                validate_cameras_for_side_views(args.cameras, stage)
            except ValueError as err:
                print(f'ERROR: {err}')
                sys.exit(1)

    try:
        session_path = one.eid2path(args.eid)
    except Exception as err:
        print(f'ERROR: Could not get session path for {args.eid}: {err}')
        sys.exit(1)

    error_lp = {}
    if args.run_lp and not args.dry:
        print(f'\nRunning Lightning Pose...')
        error_lp = process_lightning_pose(args.cameras, session_path)

        if error_lp:
            print(f'Lightning Pose errors:')
            for camera, error in error_lp.items():
                print(f'  {camera}: {error}')
        else:
            print('Lightning Pose completed successfully')

    # run Post-LP
    error_post_lp = None
    if args.run_post_lp and not args.dry:
        print(f'\nRunning Post-LP...')
        error_post_lp = process_post_lp(args.cameras, session_path)

        if error_post_lp:
            print(f'Post-LP error: {error_post_lp}')
        else:
            print('Post-LP completed successfully')

    error_mm = {}
    if args.run_mm and not args.dry:
        print('\nRunning Mighty Mouse...')
        error_mm = process_mighty_mouse(args.cameras, session_path)

        if error_mm:
            print('Mighty Mouse errors:')
            for camera, error in error_mm.items():
                print(f'  {camera}: {error}')
        else:
            print('Mighty Mouse completed successfully')

    # run Post-MM
    error_post_mm = None
    if args.run_post_mm and not args.dry:
        print('\nRunning Post-MM...')
        error_post_mm = process_post_mm(args.cameras, session_path)

        if error_post_mm:
            print(f'Post-MM error: {error_post_mm}')
        else:
            print('Post-MM completed successfully')

    error_la = {}
    if args.run_la and not args.dry:
        print(f'\nRunning Lightning Action...')
        error_la = process_lightning_action(args.cameras, session_path)

        if error_la:
            print(f'Lightning Action errors:')
            for camera, error in error_la.items():
                print(f'  {camera}: {error}')
        else:
            print('Lightning Action completed successfully')

    # run Post-LA
    error_post_la = None
    if args.run_post_la and not args.dry:
        print(f'\nRunning Post-LA...')
        error_post_la = process_post_la(args.cameras, session_path)

        if error_post_la:
            print(f'Post-LA error: {error_post_la}')
        else:
            print('Post-LA completed successfully')

    errors = [error_lp, error_post_lp, error_mm, error_post_mm, error_la, error_post_la]
    if not any(errors):
        print(f'\nFinished processing {args.eid}')
    else:
        sys.exit(1)


if __name__ == '__main__':
    args = parse_args()
    worker_id = args.worker_id if args.worker_id >= 0 else args.eid[:6]
    main(args, worker_id=worker_id)
