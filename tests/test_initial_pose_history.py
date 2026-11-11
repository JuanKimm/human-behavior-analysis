"""Regression tests using numpy and the project's lap; no model weights or GPU."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mtmc_fall.contracts import TrackedPose, SequenceCollector
from mtmc_fall.initial_history import InitialPoseHistory
from mtmc_fall.tracking import TrackingAdapter, load_tracker
from mtmc_fall.fall import OfflineFallAnalyzer


def local(frame, cam=1, lid=7, epoch=0, size=(640, 480), detector_index=0):
    return SimpleNamespace(local_id=lid, epoch=epoch, detector_index=detector_index,
        image_size=size, bbox=np.array([100, 50, 240, 400], dtype=np.float32),
        confidence=.9, partial=False, occluded=False)


def data(frame, obs=None, fps=24):
    obs = {1: [local(frame)], 2: []} if obs is None else obs
    arrays = {cam: (np.full((3, 17, 2), 100 + frame, np.float32),
                    np.full((3, 17), .9, np.float32)) for cam in (1, 2)}
    packet = SimpleNamespace(sequence=frame, timestamp=frame / fps, observations=obs)
    return packet, arrays


def committed(packet, arrays, cam=1, gid=1, row=0):
    o = packet.observations[cam][row]; xy, c = arrays[cam]; i = o.detector_index
    return TrackedPose(packet.sequence, packet.timestamp, cam, gid, o.local_id, o.epoch,
                       i, o.image_size, o.bbox, o.confidence, xy[i], c[i], o.partial, o.occluded)


class InitialHistoryTests(unittest.TestCase):
    def test_real_global_tracker_fixed_lag_and_tail_are_unchanged(self):
        legacy = load_tracker(ROOT)
        for fps in (24, 30):
            with self.subTest(fps=fps):
                def run(restore):
                    cfg = legacy.Config()
                    manager = legacy.GlobalTracker(cfg)
                    buffer = legacy.FixedLagBuffer(cfg.delay_seconds, fps)
                    h = InitialPoseHistory(fps) if restore else None
                    adapter = object.__new__(TrackingAdapter)
                    adapter.pending = {}; adapter.initial_history = h
                    output, poses = [], []
                    def emit(item):
                        packet, rows, lag, tail = adapter._convert(item)
                        output.append((packet.sequence, [(p.camera_id, p.global_id, p.local_id)
                                                        for p in rows], lag, tail))
                        poses.extend(rows)
                    for f in range(80):
                        t = f / fps
                        observations = {c: [legacy.Observation(c, f, t,
                            np.array([130., 100., 180., 300.]), .9, .9, .9,
                            np.array([1., 2.]), feature=np.array([1., 0., 0., 0.]),
                            local_id=7, detector_index=0)] for c in (1, 2)}
                        packet = legacy.Packet(f, t, {}, {1:f, 2:f}, {1:t, 2:t},
                                               {1:True, 2:True}, observations)
                        adapter.pending[f] = {c: (np.full((1,17,2), 110., np.float32),
                                                   np.full((1,17), .9, np.float32))
                                              for c in (1, 2)}
                        buffer.push(packet)
                        while buffer.ready(): emit(buffer.pop(manager))
                    while buffer.packets: emit(buffer.pop(manager, flush=True))
                    return output, poses, h
                baseline, _, _ = run(False)
                changed, poses, h = run(True)
                self.assertEqual(changed, baseline)
                self.assertEqual(min(p.frame_index for p in poses), 3)
                self.assertEqual([(p.frame_index, p.camera_id) for p in h.restored],
                                 [(0,1), (1,1), (2,1), (0,2), (1,2), (2,2)])
                c = SequenceCollector(fps)
                h.populate_collector(c, poses, 80)
                seq = c.finish()
                self.assertEqual(len(seq), 2)
                self.assertTrue(all(s.poses[0].frame_index == 0 and len(s.poses) == 80 for s in seq))

    def test_adapter_restores_first_three_frames_without_rewriting_tracking(self):
        history = InitialPoseHistory(24)
        adapter = object.__new__(TrackingAdapter)
        adapter.initial_history = history
        adapter.pending = {}
        published = []
        for frame in range(80):
            packet, arrays = data(frame)
            adapter.pending[frame] = arrays
            labels = {1: [(packet.observations[1][0], 1, 'existing')] if frame >= 3 else [], 2: []}
            out, rows, lag, tail = adapter._convert((packet, labels, .3, False))
            self.assertIs(out, packet)
            self.assertEqual((lag, tail), (.3, False))
            self.assertEqual(len(rows), int(frame >= 3))
            published.extend(rows)
        self.assertFalse(adapter.pending)
        self.assertEqual([p.frame_index for p in history.restored], [0, 1, 2])
        self.assertEqual(published[0].frame_index, 3)
        c = SequenceCollector(24)
        history.populate_collector(c, published, 80)
        sequences = c.finish()
        self.assertEqual(len(sequences), 1)
        self.assertEqual(sequences[0].name, 'g1_c1_f0')
        self.assertEqual([p.frame_index for p in sequences[0].poses], list(range(80)))
        self.assertTrue(all(not p.interpolated for p in history.restored))
        for p in history.restored:
            np.testing.assert_array_equal(p.keypoints, np.full((17, 2), 100 + p.frame_index))
        # Exercise the real absolute-frame mapping in OfflineFallAnalyzer.
        class Lifter:
            def lift(self, xy, w, h): return np.zeros((len(xy), 17, 3), np.float32)
        class Engine:
            config = {'pose_quality': {'confidence_threshold': .25}}
            def infer_skeleton_sequence(self, skel, **kwargs):
                windows = [dict(window_start=s, window_end=s+63, label='Danger',
                                status='ok', probabilities=[0, 0, 1])
                           for s in range(0, len(skel)-63, 16)]
                result = dict(frame_count=len(skel), fps=24, tcn=[], stds=[], dbn=windows)
                return SimpleNamespace(to_dict=lambda: result)
        _, _, timeline = OfflineFallAnalyzer(Lifter(), Engine()).analyze(sequences[0])
        self.assertEqual(timeline[62]['status'], 'warmup')
        self.assertEqual(timeline[63]['decision_frame'], 63)
        self.assertEqual(timeline[79]['decision_frame'], 79)

    def test_epoch_and_missing_frames_break_the_prefix(self):
        for change in ('epoch', 'missing', 'size', 'local'):
            with self.subTest(change=change):
                h = InitialPoseHistory(24)
                for f in range(4):
                    obs = local(f, epoch=int(change == 'epoch' and f >= 2),
                        lid=8 if change == 'local' and f >= 2 else 7,
                        size=(1280, 720) if change == 'size' and f >= 2 else (640, 480))
                    packet, arrays = data(f, {1: [] if change == 'missing' and f == 1 else [obs], 2: []})
                    h.append_frame(packet, arrays, [committed(packet, arrays)] if f == 3 else [])
                self.assertEqual([p.frame_index for p in h.restored], [2])

    def test_cameras_and_local_tracks_are_isolated(self):
        h = InitialPoseHistory(24)
        for f in range(4):
            packet, arrays = data(f, {1: [local(f), local(f, lid=8, detector_index=2)],
                                      2: [local(f, cam=2)]})
            rows = [committed(packet, arrays), committed(packet, arrays, cam=2, gid=2)] if f == 3 else []
            h.append_frame(packet, arrays, rows)
        self.assertEqual({p.slot for p in h.restored}, {(1, 1), (2, 2)})
        self.assertEqual(len(h.restored), 6)
        self.assertTrue(all(p.local_id == 7 for p in h.restored))

    def test_already_published_gid_is_not_backfilled_from_a_different_local_id(self):
        h = InitialPoseHistory(24)
        for f in range(5):
            packet, arrays = data(f, {1: [local(f, lid=7 if f == 0 else 8)], 2: []})
            h.append_frame(packet, arrays, [committed(packet, arrays)] if f in (0, 4) else [])
        self.assertEqual(h.restored, [])

    def test_reassigned_local_key_does_not_relabel_past_observations(self):
        h = InitialPoseHistory(24)
        for f in range(6):
            packet, arrays = data(f)
            rows = [committed(packet, arrays, gid=1 if f == 1 else 2)] if f in (1, 5) else []
            h.append_frame(packet, arrays, rows)
        self.assertEqual([(p.frame_index, p.global_id) for p in h.restored], [(0, 1)])

    def test_pending_pose_is_immutable_and_keeps_original_detector_index(self):
        h = InitialPoseHistory(24)
        for f in range(2):
            packet, arrays = data(f, {1: [local(f, detector_index=2)], 2: []})
            arrays[1][0][2] = 123
            rows = [committed(packet, arrays)] if f else []
            h.append_frame(packet, arrays, rows)
            arrays[1][0][:] = 999
            packet.observations[1][0].bbox[:] = 999
        p = h.restored[0]
        self.assertEqual(p.detector_index, 2)
        np.testing.assert_array_equal(p.keypoints, np.full((17, 2), 123))
        self.assertEqual(p.bbox[0], 100)

    def test_buffer_is_bounded_and_unconfirmed_tracks_never_get_a_gid(self):
        h = InitialPoseHistory(24, max_history_seconds=.125)
        for f in range(10):
            packet, arrays = data(f)
            h.append_frame(packet, arrays, [])
            self.assertLessEqual(sum(len(x) for x in h.pending.values()), 4)
        self.assertEqual(h.restored, [])
        self.assertGreater(h.trimmed_poses, 0)
        c = SequenceCollector(24)
        h.populate_collector(c, [], 10)
        self.assertEqual(c.finish(), [])
        self.assertEqual(h.pending, {})

    def test_confirmation_after_history_limit_restores_only_retained_prefix(self):
        h = InitialPoseHistory(24, max_history_seconds=.125)
        for f in range(8):
            packet, arrays = data(f)
            h.append_frame(packet, arrays, [committed(packet, arrays)] if f == 7 else [])
        self.assertEqual([p.frame_index for p in h.restored], [4, 5, 6])

    def test_empty_video_and_out_of_order_frames(self):
        h = InitialPoseHistory(24)
        packet, arrays = data(1)
        with self.assertRaises(ValueError): h.append_frame(packet, arrays, [])
        c = SequenceCollector(24)
        h.populate_collector(c, [], 0)
        self.assertEqual(c.finish(), [])

    def test_collector_collision_is_rejected_before_replay(self):
        h = InitialPoseHistory(24)
        for f in range(2):
            packet, arrays = data(f)
            p = committed(packet, arrays)
            h.append_frame(packet, arrays, [p] if f else [])
        c = SequenceCollector(24)
        with self.assertRaises(ValueError):
            h.populate_collector(c, [replace(p, frame_index=0, timestamp=0.)], 2)
        self.assertEqual(c.next_frame, 0)


if __name__ == '__main__':
    unittest.main()
