"""Camera lists for phase 1: one or two pre-synchronized offline inputs."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class CameraSpec:
    camera_id: int
    source: Path
    calibration: Path | None = None


def validate_cameras(cameras):
    cameras = tuple(cameras)
    if len(cameras) not in (1, 2):
        raise ValueError('Phase 1 supports 1 or 2 enabled cameras; 3+ cameras are not implemented')
    ids = [c.camera_id for c in cameras]
    if any(type(cam) is not int or cam < 1 for cam in ids) or len(set(ids)) != len(ids):
        raise ValueError('camera_id must be a unique positive integer')
    if any(not isinstance(c.source, Path) for c in cameras):
        raise ValueError('Camera source must be a pathlib.Path')
    if len({c.source.resolve() for c in cameras}) != len(cameras):
        raise ValueError('Enabled cameras must use distinct video paths')
    if len(cameras) == 2 and any(c.calibration is None for c in cameras):
        raise ValueError('Both cameras require calibration in the same metric world frame')
    return tuple(sorted(cameras, key=lambda c: c.camera_id))


def _object(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be an object')
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f'Unknown {name} keys: {sorted(unknown)}')
    return value


def _path(value, root, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty file path')
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def load_run_config(path, root):
    """Paths INSIDE JSON are project-root relative, not cwd relative."""
    from .pipeline import OfflineConfig
    root = Path(root).resolve()
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    _object(raw, ('schema_version', 'cameras', 'runtime', 'weights'), 'configuration')
    if raw.get('schema_version') != 'mtmc-cameras/1':
        raise ValueError('schema_version must be mtmc-cameras/1')
    entries = raw.get('cameras')
    if not isinstance(entries, list):
        raise ValueError('cameras must be a list')
    cameras, ids = [], set()
    for entry in entries:
        _object(entry, ('camera_id', 'enabled', 'source', 'calibration'), 'camera')
        cam = entry.get('camera_id')
        if type(cam) is not int or cam < 1 or cam in ids:
            raise ValueError('Every camera_id must be a unique positive integer, including disabled cameras')
        ids.add(cam)
        enabled = entry.get('enabled', True)
        if type(enabled) is not bool:
            raise ValueError('enabled must be true or false')
        if not enabled:
            continue
        source = _path(entry.get('source'), root, f'camera {cam} source')
        calibration = entry.get('calibration')
        calibration = None if calibration is None else _path(calibration, root, f'camera {cam} calibration')
        cameras.append(CameraSpec(cam, source, calibration))
    cameras = validate_cameras(cameras)
    runtime = _object(raw.get('runtime', {}),
                      ('device', 'imgsz', 'write_video', 'display_width', 'output_root'), 'runtime')
    device = runtime.get('device', 'cpu')
    if (not isinstance(device, str) or not (device == 'cpu' or device == 'cuda' or
            (device.startswith('cuda:') and device[5:].isdigit()))):
        raise ValueError('device must be cpu, cuda, or cuda:N')
    imgsz, width = runtime.get('imgsz', 640), runtime.get('display_width', 1280)
    write_video = runtime.get('write_video', True)
    if type(imgsz) is not int or not 256 <= imgsz <= 2048:
        raise ValueError('imgsz must be an integer in [256, 2048]')
    if type(width) is not int or width < 64 or width % 2:
        raise ValueError('display_width must be an even integer >= 64 (per camera)')
    if type(write_video) is not bool:
        raise ValueError('write_video must be true or false')
    weights = _object(raw.get('weights', {}), ('yolo', 'reid'), 'weights')
    return OfflineConfig(root=root, videos=tuple(c.source for c in cameras),
        yolo_weights=_path(weights.get('yolo', 'assets/yolo/yolo26x-pose.pt'), root, 'YOLO weights'),
        reid_weights=_path(weights.get('reid', 'weights/osnet_x1_0_msmt17.pth'), root, 'ReID weights'),
        output_root=_path(runtime.get('output_root', 'outputs/mtmc_fall'), root, 'output_root'),
        device=device, imgsz=imgsz, write_video=write_video, display_width=width,
        cameras=cameras, config_file=path)


def resolve_cameras(config):
    """Explicit configs are authoritative; retain the former Python API."""
    if config.cameras is not None:
        cameras = validate_cameras(config.cameras)
        if (len(config.videos) != len(cameras) or
                {Path(p).resolve() for p in config.videos} != {c.source.resolve() for c in cameras}):
            raise ValueError('OfflineConfig.videos and cameras describe different inputs')
        return cameras
    videos = tuple(Path(p).resolve() for p in config.videos)
    # Compatibility for old OfflineConfig(root, (v1,v2), ...) callers only.
    return validate_cameras(CameraSpec(i, path,
        Path(config.root) / f'config/calibration/camera{i}.json' if len(videos) == 2 else None)
        for i, path in enumerate(videos, 1))
