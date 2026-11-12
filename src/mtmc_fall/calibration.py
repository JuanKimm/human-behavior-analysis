"""Per-camera floor homographies; no fabricated coordinates without calibration."""
from __future__ import annotations
import json
import numpy as np
from .camera_config import validate_cameras


class CameraCalibration:
    def __init__(self, cameras):
        import cv2
        cameras = validate_cameras(cameras)
        self.camera_ids = tuple(c.camera_id for c in cameras)
        self.h, self.image_sizes, self.world_frames = {}, {}, {}
        self.use_world = all(c.calibration is not None for c in cameras)
        self.report = dict(unit='m' if self.use_world else None,
            anchor='bbox_bottom_center' if self.use_world else None,
            mode='floor' if self.use_world else 'single_camera_image_tracking', fit={},
            independent_validation='NOT_MEASURED', matching_roi_gate=False)
        for camera in cameras:
            cam = camera.camera_id
            if camera.calibration is None:
                self.report['fit'][cam] = dict(enabled=False, reason='no_floor_calibration')
                continue
            raw = json.loads(camera.calibration.read_text(encoding='utf-8-sig'))
            if not isinstance(raw, dict):
                raise ValueError(f'C{cam}: calibration must be an object')
            allowed = {'schema_version', 'camera_id', 'image_size', 'world_frame', 'unit',
                       'image_points', 'world_points'}
            if set(raw) - allowed:
                raise ValueError(f'C{cam}: unknown calibration keys: {sorted(set(raw) - allowed)}')
            if raw.get('schema_version') != 'mtmc-calibration/1' or raw.get('unit') != 'm':
                raise ValueError(f'C{cam}: expected mtmc-calibration/1 with unit m')
            if type(raw.get('camera_id')) is not int or raw['camera_id'] != cam:
                raise ValueError(f'C{cam}: calibration camera_id does not match configuration')
            size = raw.get('image_size')
            if (not isinstance(size, list) or len(size) != 2 or
                    any(type(v) is not int or v <= 0 for v in size)):
                raise ValueError(f'C{cam}: image_size must be [positive width, positive height]')
            world_frame = raw.get('world_frame')
            if not isinstance(world_frame, str) or not world_frame.strip():
                raise ValueError(f'C{cam}: a world_frame name is required')
            src = np.asarray(raw.get('image_points'), np.float64)
            dst = np.asarray(raw.get('world_points'), np.float64)
            if (src.ndim != 2 or src.shape[1:] != (2,) or len(src) < 4 or
                    src.shape != dst.shape or not np.isfinite(src).all() or not np.isfinite(dst).all()):
                raise ValueError(f'C{cam}: need >=4 finite corresponding 2D points')
            if np.any(src < 0) or np.any(src >= np.array(size)):
                raise ValueError(f'C{cam}: image points must lie within image_size')
            for points in (src, dst):
                if len(np.unique(points, axis=0)) != len(points) or np.linalg.matrix_rank(points-points.mean(0)) < 2:
                    raise ValueError(f'C{cam}: duplicate or collinear calibration points')
            # Match the old constants' float32 precision for 2-camera parity.
            src, dst = src.astype(np.float32).astype(np.float64), dst.astype(np.float32).astype(np.float64)
            h, _ = cv2.findHomography(src, dst, method=0)
            if (h is None or not np.isfinite(h).all() or abs(h[2, 2]) < 1e-12 or
                    np.linalg.matrix_rank(h) < 3):
                raise ValueError(f'C{cam}: invalid homography')
            self.h[cam] = h / h[2, 2]
            self.image_sizes[cam], self.world_frames[cam] = tuple(size), world_frame
            fitted = cv2.perspectiveTransform(src.reshape(-1, 1, 2), self.h[cam]).reshape(-1, 2)
            if not np.isfinite(fitted).all():
                raise ValueError(f'C{cam}: nonfinite calibration projection')
            self.report['fit'][cam] = dict(image_size=size, world_frame=world_frame,
                calibration_file=str(camera.calibration), image_points=src.tolist(), world_points=dst.tolist(),
                H_image_to_world=self.h[cam].tolist(),
                fit_rmse_m=float(np.sqrt(np.mean(np.sum((fitted-dst)**2, axis=1)))))
        if len(set(self.world_frames.values())) > 1:
            raise ValueError('All active floor calibrations must share the same world_frame')

    def check_size(self, cam, size, allow_resize=False):
        if cam not in self.camera_ids:
            raise ValueError(f'Unknown camera ID: {cam}')
        if cam in self.h and tuple(size) != self.image_sizes[cam] and not allow_resize:
            raise ValueError(f'C{cam}: video size {tuple(size)} != calibration {self.image_sizes[cam]}')

    def project(self, cam, point, size):
        if cam not in self.camera_ids:
            raise ValueError(f'Unknown camera ID: {cam}')
        if cam not in self.h:
            return None
        p = np.asarray(point, np.float64) * np.asarray(self.image_sizes[cam]) / np.asarray(size)
        q = self.h[cam] @ np.r_[p, 1.]
        if not np.isfinite(q).all() or abs(q[2]) < 1e-8:
            return None
        world = q[:2] / q[2]
        return world if np.linalg.norm(world) < 1000 else None
