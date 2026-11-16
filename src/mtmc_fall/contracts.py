from __future__ import annotations
from dataclasses import dataclass, fields, replace
import numpy as np

SCHEMA_VERSION = 'mtmc-fall/1'


def snapshot(value, shape, confidence=False):
    a = np.array(value, dtype=np.float32, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'Expected finite {shape}, got {a.shape}')
    if confidence and np.any((a < 0) | (a > 1)):
        raise ValueError('Confidence must be in [0,1]')
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class TrackedPose:
    frame_index: int
    timestamp: float
    camera_id: int
    global_id: int
    local_id: int
    epoch: int
    detector_index: int
    image_size: tuple[int, int]
    bbox: np.ndarray
    detection_confidence: float
    keypoints: np.ndarray
    confidence: np.ndarray
    partial: bool = False
    occluded: bool = False
    # True only for offline gap filling; never a real detector observation.
    interpolated: bool = False

    def __post_init__(self):
        if self.frame_index < 0 or (type(self.camera_id) is not int or self.camera_id < 1) or self.global_id < 1:
            raise ValueError('Invalid frame/camera/global ID')
        if self.local_id < 0 or self.epoch < 0 or self.detector_index < 0:
            raise ValueError('Invalid local identity/detector index')
        if not np.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError('Invalid timestamp')
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError('Invalid image size')
        if not np.isfinite(self.detection_confidence) or not 0 <= self.detection_confidence <= 1:
            raise ValueError('Invalid detection confidence')
        if self.interpolated and (self.detection_confidence != 0 or np.any(np.asarray(self.confidence) != 0)):
            raise ValueError('Interpolated poses must have zero observation confidence')
        object.__setattr__(self, 'image_size', tuple(self.image_size))
        for name, shape, conf in [('bbox', (4,), False), ('keypoints', (17, 2), False), ('confidence', (17,), True)]:
            object.__setattr__(self, name, snapshot(getattr(self, name), shape, conf))

    @property
    def slot(self):
        return self.global_id, self.camera_id

    @property
    def identity(self):
        return self.global_id, self.camera_id, self.local_id, self.epoch, self.image_size

    def to_dict(self):
        return {f.name: (getattr(self, f.name).tolist() if isinstance(getattr(self, f.name), np.ndarray)
                         else getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class PoseSequence:
    poses: tuple[TrackedPose, ...]
    fps: float

    def __post_init__(self):
        object.__setattr__(self, 'poses', tuple(self.poses))
        if not self.poses or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('A nonempty sequence and positive fps are required')
        first = self.poses[0]
        for i, p in enumerate(self.poses):
            if (p.slot != first.slot or p.image_size != first.image_size
                    or p.frame_index != first.frame_index + i):
                raise ValueError('Sequence must contain one GID/camera/size on a contiguous source-frame grid')
            if not np.isclose(p.timestamp, p.frame_index / self.fps, rtol=0, atol=1e-6):
                raise ValueError('Sequence timestamp does not match source frame')

    @property
    def name(self):
        p = self.poses[0]
        return f'g{p.global_id}_c{p.camera_id}_f{p.frame_index}'


class SequenceCollector:
    """Offline GID/camera histories; bridge only bounded, bracketed short gaps.

    Local IDs/epochs are provenance, not the fall-analysis identity. Frames are
    never dropped or time-compressed. Synthetic poses stay out of tracking logs
    and have zero detector/joint confidence. Long gaps and image-size changes
    start new sequences, and therefore new DBN states.
    """
    def __init__(self, fps, max_gap_seconds=0.2, confidence_threshold=0.25,
                 min_endpoint_joint_ratio=0.5):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid fps')
        if not np.isfinite(max_gap_seconds) or max_gap_seconds < 0:
            raise ValueError('Invalid maximum gap')
        if not 0 <= confidence_threshold <= 1 or not 0 <= min_endpoint_joint_ratio <= 1:
            raise ValueError('Invalid interpolation quality thresholds')
        self.fps, self.next_frame = float(fps), 0
        self.max_gap_frames = int(np.floor(max_gap_seconds * self.fps + 1e-9))
        self.confidence_threshold = float(confidence_threshold)
        self.min_endpoint_joint_ratio = float(min_endpoint_joint_ratio)
        self.active, self.completed = {}, []

    def _close(self, slot):
        self.completed.append(PoseSequence(tuple(self.active.pop(slot)), self.fps))

    def _bridge(self, left, right):
        gap = right.frame_index - left.frame_index - 1
        if gap <= 0:
            return []
        width, height = left.image_size
        def valid(p):
            xy = p.keypoints
            return ((p.confidence >= self.confidence_threshold)
                    & (p.confidence > 0) & ~np.all(xy == 0, axis=1)
                    & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                    & (xy[:, 1] >= 0) & (xy[:, 1] < height))
        shared = valid(left) & valid(right)
        if shared.mean() < self.min_endpoint_joint_ratio or not shared.any():
            return None
        result = []
        for step in range(1, gap + 1):
            alpha = step / (gap + 1)
            xy = np.zeros((17, 2), dtype=np.float32)
            xy[shared] = (1 - alpha) * left.keypoints[shared] + alpha * right.keypoints[shared]
            frame = left.frame_index + step
            result.append(replace(left, frame_index=frame, timestamp=frame / self.fps,
                bbox=(1 - alpha) * left.bbox + alpha * right.bbox,
                keypoints=xy, confidence=np.zeros(17, dtype=np.float32),
                detection_confidence=0., partial=True, occluded=True, interpolated=True))
        return result

    def append_frame(self, index, poses):
        poses = list(poses)
        if index != self.next_frame:
            raise ValueError('Append each source frame once in order, including empty frames')
        slots = [p.slot for p in poses]
        if len(set(slots)) != len(slots) or any(p.frame_index != index for p in poses):
            raise ValueError('Duplicate identity/camera slot or incorrect frame')
        if any(p.interpolated for p in poses):
            raise ValueError('Collector input must contain measured poses only')
        for p in poses:
            if not np.isclose(p.timestamp, index / self.fps, rtol=0, atol=1e-6):
                raise ValueError('Incorrect timestamp')
        incoming = {p.slot: p for p in poses}
        for slot in list(self.active):
            last = self.active[slot][-1]
            p = incoming.get(slot)
            if p is None:
                if index - last.frame_index > self.max_gap_frames:
                    self._close(slot)
                continue
            gap = index - last.frame_index - 1
            if p.image_size != last.image_size or gap > self.max_gap_frames:
                self._close(slot)
                continue
            fill = self._bridge(last, p)
            if fill is None:
                self._close(slot)
            else:
                self.active[slot].extend(fill)
        for p in poses:
            self.active.setdefault(p.slot, []).append(p)
        self.next_frame += 1

    def finish(self):
        # No forward extrapolation at the end of a track/video.
        for slot in list(self.active):
            self._close(slot)
        return sorted(self.completed, key=lambda s: (s.poses[0].global_id,
                      s.poses[0].camera_id, s.poses[0].frame_index))
