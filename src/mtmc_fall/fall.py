from __future__ import annotations
from collections import defaultdict
import json
import numpy as np
from runtime.evaluation import make_timeline


class OfflineFallAnalyzer:
    """Analyze a GID/camera history including bounded offline gap interpolation.

    Collector-produced histories keep local-ID changes and short gaps together,
    so DBN state persists inside a history. Independent people/cameras and long
    gaps still start separate calls and reset DBN state.
    """
    def __init__(self, lifter, engine, max_interpolated_ratio=0.1, max_preserved_invalid_windows=1):
        self.lifter, self.engine = lifter, engine
        self.max_interpolated_ratio = max_interpolated_ratio
        self.max_preserved_invalid_windows = max_preserved_invalid_windows

    def analyze(self, sequence):
        poses = sequence.poses; first = poses[0]
        xy = np.stack([p.keypoints for p in poses])
        confidence = np.stack([p.confidence for p in poses])
        threshold = float(self.engine.config.get('pose_quality', {}).get('confidence_threshold', .25))
        interpolated = np.array([p.interpolated for p in poses], dtype=bool)
        detected = (confidence >= threshold).any(axis=1) & ~interpolated
        min_joints = float(self.engine.config.get('pose_quality', {}).get('min_valid_joint_ratio', .5))
        observed = ~interpolated & detected & ((confidence >= threshold).mean(axis=1) >= min_joints)
        skeleton = np.asarray(self.lifter.lift(xy, *first.image_size), dtype=np.float32)
        if skeleton.shape != (len(poses), 17, 3) or not np.isfinite(skeleton).all():
            raise ValueError('Lifter output does not match the input sequence')
        result = self.engine.infer_skeleton_sequence(skeleton, source=sequence.name, fps=sequence.fps,
                                                     detected=detected, confidence=confidence,
                                                     interpolated=interpolated,
                                                     max_interpolated_ratio=self.max_interpolated_ratio,
                                                     max_preserved_invalid_windows=self.max_preserved_invalid_windows).to_dict()
        if int(result['frame_count']) != len(poses):
            raise RuntimeError('Inference frame count mismatch')
        result['continuity'] = dict(identity='global_id,camera_id',
            interpolated_frames=int(interpolated.sum()),
            max_interpolated_ratio=self.max_interpolated_ratio,
            max_preserved_invalid_windows=self.max_preserved_invalid_windows)
        windows = {r['window_end']: r for r in result['dbn']}
        timeline = []
        for row in make_timeline(result):
            decision = row['dbn_decision_frame']
            window = windows.get(decision)
            quality = None
            if window is not None:
                c = confidence[window['window_start']:window['window_end'] + 1]
                quality = {'valid_joint_ratio': float((c >= threshold).mean()),
                           'mean_joint_confidence': float(c.mean()), 'confidence_threshold': threshold}
            i = row['frame_idx']
            status = row['dbn_status'] or 'warmup'
            if not observed[i]:
                status = 'interpolated' if interpolated[i] else 'insufficient_pose'
            valid = status == 'ok' and row['dbn_label'] in ('Normal', 'Precursor', 'Danger')
            probability = row['dbn_probabilities'] if valid else None
            timeline.append(dict(frame_index=first.frame_index + row['frame_idx'],
                timestamp=(first.frame_index + row['frame_idx']) / sequence.fps,
                global_id=first.global_id, camera_id=first.camera_id, sequence_id=sequence.name,
                label=row['dbn_label'] if valid else None, status=status,
                observed=bool(observed[i]), interpolated=bool(interpolated[i]),
                probabilities=None if probability is None else json.loads(probability),
                decision_frame=None if decision is None else first.frame_index + decision,
                window_start=None if window is None else first.frame_index + window['window_start'],
                window_end=None if window is None else first.frame_index + window['window_end'],
                pose_quality=quality))
        return skeleton, result, timeline


def select_camera_results(rows, *, fps=None, hold_seconds=0.2, frame_count=None):
    """Select independently computed camera results, then bound display-only hold.

    Held results never re-enter inference, outrank valid current camera results,
    or renew their own expiry. No hold is created before the first valid result.
    Pass fps and frame_count to cover terminal observation gaps as well.
    """
    if not np.isfinite(hold_seconds) or hold_seconds < 0:
        raise ValueError('Invalid hold duration')
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError('Invalid fps')
    hold_frames = 0 if fps is None else int(np.floor(fps * hold_seconds + 1e-9))
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[int(row['frame_index'])][int(row['global_id'])].append(row)
    if frame_count is not None:
        if not isinstance(frame_count, int) or frame_count < 0:
            raise ValueError('Invalid frame count')
        if any(frame < 0 or frame >= frame_count for frame in groups):
            raise ValueError('Risk row outside video')
        frames = range(frame_count)
    elif groups and hold_frames:
        frames = range(min(groups), max(groups) + 1)
    else:
        frames = sorted(groups)
    selected, previous = [], {}
    for frame in frames:
        current = groups.get(frame, {})
        for gid in list(previous):
            if frame - previous[gid]['frame_index'] > hold_frames:
                del previous[gid]
        for gid in sorted(set(current) | set(previous)):
            cameras = current.get(gid, [])
            if len({r['camera_id'] for r in cameras}) != len(cameras):
                raise ValueError('Duplicate per-camera decision')
            eligible = [r for r in cameras if r['status'] == 'ok'
                        and r.get('observed', True) and r['label'] in ('Normal', 'Precursor', 'Danger')
                        and r['pose_quality'] is not None]
            best = max(eligible, key=lambda r: (r['pose_quality']['valid_joint_ratio'],
                        r['pose_quality']['mean_joint_confidence'], -r['camera_id']), default=None)
            timestamp = frame / fps if fps is not None else cameras[0]['timestamp']
            result = dict(frame_index=frame, timestamp=timestamp, global_id=gid,
                selected_camera_id=None if best is None else best['camera_id'],
                selected_sequence_id=None if best is None else best.get('sequence_id'),
                status='unavailable' if best is None else 'ok',
                label=None if best is None else best['label'],
                probabilities=None if best is None else best['probabilities'],
                decision_frame=None if best is None else best['decision_frame'],
                held_from_frame=None, hold_age_frames=0,
                cameras=sorted(cameras, key=lambda r: r['camera_id']))
            if best is not None:
                previous[gid] = result
            elif gid in previous:
                last = previous[gid]
                for key in ('selected_camera_id', 'selected_sequence_id', 'label',
                            'probabilities', 'decision_frame'):
                    result[key] = last[key]
                result.update(status='held', held_from_frame=last['frame_index'],
                              hold_age_frames=frame - last['frame_index'])
            selected.append(result)
    return selected
