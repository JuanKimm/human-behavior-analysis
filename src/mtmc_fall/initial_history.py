"""Restore measured pre-GID poses for offline fall analysis only.

Published tracking rows and the global tracker are never rewritten. Restoration
uses only the uninterrupted prefix of the same camera/local-ID/epoch/size, at
the first committed observation of a GID in that camera. It does not fill later
association failures or guess links between different local tracks.
"""
from __future__ import annotations
from collections import defaultdict, deque
import math
from .contracts import TrackedPose, snapshot


class InitialPoseHistory:
    def __init__(self, fps, max_history_seconds=3.0):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid fps')
        if not math.isfinite(max_history_seconds) or max_history_seconds < 0:
            raise ValueError('Invalid initial history duration')
        self.fps = float(fps)
        self.max_history_seconds = float(max_history_seconds)
        self.max_frames = int(math.floor(fps * max_history_seconds + 1e-9))
        self.next_frame = 0
        self.pending = {}
        self.seen_keys, self.seen_slots = set(), set()
        self.restored = []
        self.confirmed_at = {}
        self.trimmed_poses = 0

    @staticmethod
    def _key(p):
        return p.camera_id, p.local_id, p.epoch

    def append_frame(self, packet, pose_arrays, committed):
        """Called on source-ordered buffer output, before detector arrays expire."""
        index = packet.sequence
        if index != self.next_frame:
            raise ValueError('Initial history requires each source frame once in order')
        if not math.isclose(packet.timestamp, index / self.fps, rel_tol=0, abs_tol=1e-6):
            raise ValueError('Initial history timestamp does not match source frame')
        committed = list(committed)
        if any(p.frame_index != index for p in committed):
            raise ValueError('Committed pose belongs to a different frame')
        if len({p.slot for p in committed}) != len(committed):
            raise ValueError('Duplicate committed GID/camera slot')
        if len({self._key(p) for p in committed}) != len(committed):
            raise ValueError('Duplicate committed local identity')

        current = {}
        for cam, observations in packet.observations.items():
            xy, confidence = pose_arrays[cam]
            for obs in observations:
                if obs.bbox is None:
                    continue
                key = (cam, int(obs.local_id), int(obs.epoch))
                if key in current:
                    raise ValueError('Duplicate local identity in source frame')
                current[key] = (cam, obs, xy, confidence)
        # Missing observations or epoch changes break the retrospective link.
        # Existing SequenceCollector gap interpolation remains a separate policy.
        for key in list(self.pending):
            if key not in current:
                del self.pending[key]

        for key, (cam, obs, xy, confidence) in current.items():
            if key in self.seen_keys:
                continue
            detector_index = int(obs.detector_index)
            if not 0 <= detector_index < len(xy):
                raise RuntimeError('Lost detector-to-pose row mapping in initial history')
            size = tuple(obs.image_size)
            history = self.pending.setdefault(key, deque())
            if history and history[-1]['image_size'] != size:
                history.clear()
            history.append(dict(frame_index=index, timestamp=float(packet.timestamp),
                camera_id=cam, local_id=key[1], epoch=key[2],
                detector_index=detector_index, image_size=size,
                bbox=snapshot(obs.bbox, (4,)), detection_confidence=float(obs.confidence),
                keypoints=snapshot(xy[detector_index], (17, 2)),
                confidence=snapshot(confidence[detector_index], (17,), confidence=True),
                partial=bool(obs.partial), occluded=bool(obs.occluded)))
            while history and index - history[0]['frame_index'] > self.max_frames:
                history.popleft()
                self.trimmed_poses += 1

        for p in committed:
            key = self._key(p)
            history = self.pending.pop(key, ())
            if key not in self.seen_keys and p.slot not in self.seen_slots and history:
                if (history[-1]['frame_index'] != index or
                        history[-1]['image_size'] != p.image_size):
                    raise ValueError('Initial history does not end at the committed observation')
                prefix = [TrackedPose(global_id=p.global_id, **raw)
                          for raw in history if raw['frame_index'] < index]
                self.restored.extend(prefix)
                if prefix:
                    self.confirmed_at[p.slot] = index
            self.seen_keys.add(key)
            self.seen_slots.add(p.slot)
        self.next_frame += 1

    def populate_collector(self, collector, committed, frame_count):
        """Replay the original frame grid, merging restored and committed poses."""
        if frame_count != self.next_frame or collector.next_frame != 0:
            raise ValueError('History/frame count mismatch or nonempty collector')
        if not math.isclose(collector.fps, self.fps, rel_tol=0, abs_tol=1e-9):
            raise ValueError('History/collector fps mismatch')
        by_frame = defaultdict(list)
        occupied = set()
        for poses in (committed, self.restored):
            for p in poses:
                key = (p.frame_index, p.camera_id, p.global_id)
                if not 0 <= p.frame_index < frame_count or key in occupied:
                    raise ValueError('Restored history conflicts with committed tracking')
                occupied.add(key)
                by_frame[p.frame_index].append(p)
        for index in range(frame_count):
            collector.append_frame(index, sorted(by_frame.get(index, ()),
                                   key=lambda p: (p.camera_id, p.global_id)))
        self.pending.clear()  # Never-confirmed tracks are not assigned a GID.

    def report(self):
        return dict(enabled=True, max_history_seconds=self.max_history_seconds,
                    restored_poses=len(self.restored), restored_camera_histories=len(self.confirmed_at),
                    trimmed_pending_poses=self.trimmed_poses,
                    policy='first_gid_camera_observation_same_contiguous_local_id_epoch_size',
                    scope='offline_fall_analysis_only', published_tracking_unchanged=True)
