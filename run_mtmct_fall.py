"""Offline tracking + fall analysis: python run_mtmct_fall.py --config config/cameras.json"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/cameras.json',
                        help='Camera JSON file; paths inside JSON are relative to project root')
    parser.add_argument('--check-config', action='store_true',
                        help='Check configuration, calibration and video metadata without loading AI models')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from mtmc_fall.camera_config import load_run_config, resolve_cameras
    from mtmc_fall.calibration import CameraCalibration
    from mtmc_fall.video import MultiVideoReader
    from mtmc_fall.pipeline import run_offline
    try:
        config = load_run_config(args.config, ROOT)
        cameras = resolve_cameras(config)
        calibration = CameraCalibration(cameras)
        reader = MultiVideoReader({c.camera_id: c.source for c in cameras}, SimpleNamespace)
        try:
            for cam, info in reader.info.items():
                calibration.check_size(cam, (info['width'], info['height']))
            info = dict(camera_count=len(cameras), camera_ids=list(reader.camera_ids),
                        tracking_mode=calibration.report['mode'], fps=reader.fps,
                        frame_count=reader.frame_count, videos=reader.info,
                        model_weights_checked=False)
        finally:
            reader.close()
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        if not args.check_config:
            print(run_offline(config))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
