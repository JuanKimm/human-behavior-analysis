from __future__ import annotations
import json
from collections import defaultdict
import numpy as np
from .video import MultiVideoReader


# OpenCV uses BGR (blue, green, red), not RGB.
# Boxes show DBN risk; GID text and skeletons keep a stable identity color.
RISK_COLORS = {
    'Normal': (0, 200, 0),      # green
    'Precursor': (0, 255, 255),  # yellow
    'Danger': (0, 0, 255),       # red
}
TRACK_COLORS = (
    (0, 200, 0),      # green
    (255, 180, 0),    # sky blue
    (255, 80, 80),    # blue
    (220, 80, 180),   # purple
    (200, 200, 0),    # cyan
    (100, 210, 150),  # mint green
    (255, 150, 200),  # lavender
    (180, 210, 100),  # turquoise
)


def identity_color(global_id):
    """Keep each GID's text/skeleton color stable across risk changes and views."""
    return TRACK_COLORS[(int(global_id) - 1) % len(TRACK_COLORS)]


def overlay_color(global_id, risk):
    """Box color from this GID's selected DBN result; gray when unavailable.

    Keep the global_id argument for compatibility with existing callers.
    """
    if risk.get('status') in ('ok', 'held') and risk.get('label') in RISK_COLORS:
        return RISK_COLORS[risk['label']]
    return UNKNOWN_COLOR



# COCO17 keypoint order (zero-based):
# nose, left/right eye, left/right ear, left/right shoulder, left/right elbow,
# left/right wrist, left/right hip, left/right knee, left/right ankle.
SKELETON_CONFIDENCE = 0.5
SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def _draw_skeleton(cv2, frame, pose, color):
    """Draw this camera/frame's measured 2D pose; never fill missing joints."""
    points = np.asarray(pose.keypoints, dtype=np.float64)
    confidence = np.asarray(pose.confidence, dtype=np.float64)
    if points.shape != (17, 2) or confidence.shape != (17,):
        return
    height, width = frame.shape[:2]
    source_width, source_height = pose.image_size
    if min(width, height, source_width, source_height) <= 0:
        return
    valid = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(confidence)
        & (confidence >= SKELETON_CONFIDENCE)
        & (points[:, 0] >= 0) & (points[:, 0] < source_width)
        & (points[:, 1] >= 0) & (points[:, 1] < source_height)
        & ~np.all(points == 0, axis=1)
    )
    # Coordinates are source-image pixels, not model input (imgsz) pixels.
    pixels = np.zeros((17, 2), dtype=np.int32)
    pixels[valid] = np.rint(
        points[valid] * np.array([width / source_width, height / source_height])
    ).astype(np.int32)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)
    thickness = max(2, round(min(width, height) / 360))
    radius = max(3, thickness + 1)
    for a, b in SKELETON_EDGES:
        if valid[a] and valid[b]:
            start, end = tuple(map(int, pixels[a])), tuple(map(int, pixels[b]))
            cv2.line(frame, start, end, (20, 20, 20), thickness + 2, cv2.LINE_AA)
            cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
    for point in pixels[valid]:
        center = tuple(map(int, point))
        cv2.circle(frame, center, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_jsonl_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def save_sequence(directory, sequence, skeleton, inference):
    first = sequence.poses[0]
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / (sequence.name + '.npz'),
        keypoints_2d=np.stack([p.keypoints for p in sequence.poses]),
        confidence=np.stack([p.confidence for p in sequence.poses]), skeletons_3d=skeleton,
        interpolated=np.array([p.interpolated for p in sequence.poses], dtype=bool),
        local_ids=np.array([p.local_id for p in sequence.poses]),
        epochs=np.array([p.epoch for p in sequence.poses]),
        frame_indices=np.array([p.frame_index for p in sequence.poses]),
        timestamps=np.array([p.timestamp for p in sequence.poses]),
        global_id=first.global_id, camera_id=first.camera_id, fps=sequence.fps, image_size=first.image_size)
    write_json(directory / (sequence.name + '.json'), dict(global_id=first.global_id, camera_id=first.camera_id,
        source_start_frame=first.frame_index, source_end_frame=sequence.poses[-1].frame_index,
        window_indexing='zero_based_inclusive_relative_to_sequence',
        interpolated_frame_indices=[p.frame_index for p in sequence.poses if p.interpolated],
        inference=inference))


# Panel layout. All colors are OpenCV BGR.
PANEL_WIDTH = 1120
# The complete dashboard fits within half of each source frame in both axes.
PANEL_MAX_FRACTION = 0.48
PANEL_MARGIN = 12
PANEL_OPACITY = 0.76
PANEL_HEIGHT = 316
STATE_COLORS = {
    'Normal': RISK_COLORS['Normal'], 'Non-Danger': RISK_COLORS['Normal'],
    'Precursor': RISK_COLORS['Precursor'], 'Danger': RISK_COLORS['Danger'],
}
UNKNOWN_COLOR = (90, 90, 90)


class _ModelDisplay:
    """Project saved windows with the original hold-last rule; no inference."""
    def __init__(self, inference, key, label_key, probability_key, labels):
        self.rows = sorted(inference.get(key, []), key=lambda row: int(row['window_end']))
        self.ends = np.array([int(row['window_end']) for row in self.rows], dtype=np.int64)
        self.label_key, self.probability_key, self.labels = label_key, probability_key, labels
        self.frame_count = int(inference['frame_count'])

    def at(self, frame_index):
        i = int(np.searchsorted(self.ends, frame_index, side='right')) - 1
        return None if i < 0 else self.rows[i]

    def label(self, row):
        if row is None or row.get('status') != 'ok':
            return None
        label = row.get(self.label_key)
        return label if label in self.labels else None

    def timeline(self, width, height):
        # Full offline history, including future decisions, as in the reference.
        strip = np.full((height, width, 3), UNKNOWN_COLOR, dtype=np.uint8)
        n = self.frame_count
        for i, row in enumerate(self.rows):
            start = max(0, int(row['window_end']))
            end = min(n, int(self.rows[i + 1]['window_end']) if i + 1 < len(self.rows) else n)
            if end <= start or start >= n:
                continue
            x1, x2 = round(start * width / n), round(end * width / n)
            strip[:, x1:x2] = STATE_COLORS.get(self.label(row), UNKNOWN_COLOR)
        return strip


class _VideoPanel:
    def __init__(self, inference, camera_id, expected_frames, expected_fps, global_id=None, source_start=0):
        self.frame_count = int(inference['frame_count'])
        self.fps = float(inference['fps'])
        if self.frame_count != expected_frames or abs(self.fps - expected_fps) > 1e-6:
            raise ValueError('Saved fall results do not match the rendered video')
        self.camera_id = camera_id
        self.global_id = global_id
        self.source_start = int(source_start)
        self.models = [
            _ModelDisplay(inference, 'tcn', 'label', 'probabilities', ('Non-Danger', 'Danger')),
            _ModelDisplay(inference, 'stds', 'pre_crf_label', 'pre_crf_probabilities', ('Normal', 'Precursor', 'Danger')),
            _ModelDisplay(inference, 'dbn', 'label', 'probabilities', ('Normal', 'Precursor', 'Danger')),
        ]
        self.strips = [model.timeline(984, 14) for model in self.models]

    @staticmethod
    def _text(cv2, frame, value, pos, scale=.52, color=(235, 235, 235), thickness=1):
        cv2.putText(frame, str(value), pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    def draw(self, frame, frame_index, total_frames=None, held=False):
        import cv2
        # Draw at a stable design resolution, then fit the complete panel to the
        # available source frame. A same-size dark background remains translucent.
        h, w = frame.shape[:2]
        margin = min(PANEL_MARGIN, max(0, min(h, w) // 20))
        width = min(PANEL_WIDTH, max(1, int(w * PANEL_MAX_FRACTION)), w - 2 * margin)
        scale = min(width / 1120., max(1, int(h * PANEL_MAX_FRACTION)) / PANEL_HEIGHT,
                    (h - 2 * margin) / PANEL_HEIGHT)
        width, height = max(1, round(1120 * scale)), max(1, round(PANEL_HEIGHT * scale))
        roi = frame[margin:margin + height, margin:margin + width]
        base = cv2.resize(roi, (1120, PANEL_HEIGHT), interpolation=cv2.INTER_LINEAR)
        panel = cv2.addWeighted(base, 1. - PANEL_OPACITY, np.zeros_like(base), PANEL_OPACITY, 0.)
        text = lambda value, pos, **kw: self._text(cv2, panel, value, pos, **kw)
        source_frame = frame_index + self.source_start
        total_frames = self.frame_count if total_frames is None else total_frames
        text(f'Frame {source_frame + 1}/{total_frames}   Time {source_frame / self.fps:.2f}s / {total_frames / self.fps:.2f}s',
             (12, 25), scale=.64, thickness=2)
        identity = 'No tracked person' if self.global_id is None else f'G{self.global_id}'
        identity += ' HOLD' if held else ''
        text(f'C{self.camera_id} | {identity} | windows: sequence-relative', (672, 25), scale=.48)
        titles = ('Skeleton-TCN', 'ST-DS-Transformer', 'DBN')
        for index, (title, model) in enumerate(zip(titles, self.models)):
            x, top, card_w = 12 + index * 368, 40, 360
            cv2.rectangle(panel, (x, top), (x + card_w - 1, 221), (140, 140, 140), 1)
            text(title, (x + 10, 64), scale=.62, thickness=2)
            row = model.at(frame_index)
            label = model.label(row)
            if label is None:
                status = 'Not available yet' if row is None else str(row.get('status') or 'N/A')
                text(status, (x + 10, 94), color=(185, 185, 185))
            else:
                color = STATE_COLORS[label]
                cv2.rectangle(panel, (x + 10, 75), (x + 163, 102), color, -1)
                text(label, (x + 16, 96), scale=.55, color=(20, 20, 20), thickness=2)
            if row is not None:
                text(f"window: {row['window_start']}-{row['window_end']}", (x + 176, 94), scale=.43)
            if index == 1:
                post = (row.get('post_crf_label') if label is not None else None) or 'N/A'
                text(f'Bars/label: pre-CRF | CRF: {post}', (x + 10, 121), scale=.41)
            probs = None if row is None or label is None else row.get(model.probability_key)
            if probs is not None:
                probs = np.asarray(probs, dtype=np.float64)
                if probs.shape != (len(model.labels),) or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
                    probs = None
            for j, name in enumerate(model.labels):
                y = 145 + j * 28
                text(name, (x + 10, y), scale=.48)
                bar_x, bar_w = x + 115, 176
                cv2.rectangle(panel, (bar_x, y - 13), (bar_x + bar_w - 1, y + 2), (70, 70, 70), -1)
                if probs is None:
                    value = 'N/A'
                else:
                    p = float(probs[j]); filled = round(p * bar_w)
                    if filled:
                        cv2.rectangle(panel, (bar_x, y - 13), (bar_x + filled - 1, y + 2), STATE_COLORS[name], -1)
                    value = f'{p:.4f}'
                text(value, (x + 299, y), scale=.43)
        for i, (short, model, strip) in enumerate(zip(('TCN', 'ST-DS pre', 'DBN'), self.models, self.strips)):
            y = 232 + 25 * i
            text(short, (14, y + 13), scale=.46)
            panel[y:y + 14, 124:1108] = strip
            # Frame cells cover [0,N); center the cursor on the current frame.
            cursor = 124 + min(983, int((frame_index + .5) * 984 / self.frame_count))
            cv2.line(panel, (cursor, y - 2), (cursor, y + 16), (255, 255, 255), 2)
        text('Timeline: current GID sequence | Gray: unavailable | White: current frame', (124, 309), scale=.4)
        roi[:] = cv2.resize(panel, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def _load_sequence_panels(output_path, fps):
    """Read existing first-merge results only; no models or new decisions."""
    from pathlib import Path
    panels = {}
    directory = Path(output_path).parent / 'sequences'
    for path in sorted(directory.glob('*.json')):
        with path.open(encoding='utf-8') as stream:
            saved = json.load(stream)
        first, last = int(saved['source_start_frame']), int(saved['source_end_frame'])
        camera_id, global_id = int(saved['camera_id']), int(saved['global_id'])
        inference = saved['inference']
        name = f'g{global_id}_c{camera_id}_f{first}'
        panels[name] = _VideoPanel(inference, camera_id, last - first + 1, fps,
                                  global_id=global_id, source_start=first)
    return panels


def _draw_held_box(cv2, frame, bbox, color):
    """Dashed last-known position; never pretend it is a fresh detection."""
    x1, y1, x2, y2 = map(int, np.rint(bbox))
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                 ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        start, end = np.array(a, dtype=float), np.array(b, dtype=float)
        distance = float(np.linalg.norm(end - start))
        if distance <= 0:
            continue
        direction = (end - start) / distance
        for offset in range(0, int(distance) + 1, 16):
            p = tuple(np.rint(start + direction * offset).astype(int))
            q = tuple(np.rint(start + direction * min(offset + 9, distance)).astype(int))
            cv2.line(frame, p, q, color, 2, cv2.LINE_AA)


def render_video(paths, output_path, poses, risks, legacy, display_width=1280, *, hold_seconds=0.2):
    import cv2
    by_frame = defaultdict(list)
    for p in poses:
        by_frame[p.frame_index].append(p)
    decisions = {(r['frame_index'], r['global_id']): r for r in risks}
    reader = MultiVideoReader(paths, legacy.Packet)
    writer = None
    try:
        panels = _load_sequence_panels(output_path, reader.fps)
        displayed = {cam: None for cam in reader.camera_ids}
        last_poses, last_panels = {}, {}
        hold_frames = int(np.floor(reader.fps * hold_seconds + 1e-9))
        empty_panels = {cam: _VideoPanel(dict(frame_count=reader.frame_count, fps=reader.fps,
                                  tcn=[], stds=[], dbn=[]), cam, reader.frame_count, reader.fps)
                        for cam in reader.camera_ids}
        while (packet := reader.next()) is not None:
            measured = by_frame[packet.sequence]
            current_slots = {p.slot for p in measured}
            last_poses.update({p.slot: p for p in measured})
            for slot in list(last_poses):
                if packet.sequence - last_poses[slot].frame_index > hold_frames:
                    del last_poses[slot]
            # Show a short-lived dashed last-known box when an observation is
            # missing. Never draw a fabricated or frozen YOLO skeleton.
            ghosts = [p for slot, p in last_poses.items() if slot not in current_slots
                      and decisions.get((packet.sequence, p.global_id), {}).get('status') in ('ok', 'held')]
            drawing = [(p, False) for p in measured] + [(p, True) for p in ghosts]
            for p, ghost in drawing:
                frame = packet.frames[p.camera_id]
                risk = decisions.get((packet.sequence, p.global_id), {})
                box_color = overlay_color(p.global_id, risk)
                gid_color = identity_color(p.global_id)
                if not ghost:
                    _draw_skeleton(cv2, frame, p, gid_color)
                x1, y1, x2, y2 = np.rint(p.bbox).astype(int)
                if ghost:
                    _draw_held_box(cv2, frame, p.bbox, box_color)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                valid_risk = risk.get('status') in ('ok', 'held') and risk.get('label') in RISK_COLORS
                label = risk['label'] if valid_risk else 'N/A'
                camera = risk.get('selected_camera_id') if valid_risk else None
                text = f'G{p.global_id} {label}' + (f' [C{camera}]' if camera is not None else '')
                if risk.get('status') == 'held':
                    text += ' HOLD'
                elif ghost:
                    text += ' POS HOLD'
                cv2.putText(frame, text, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, gid_color, 2, cv2.LINE_AA)
            # A single visible GID per camera keeps the compact panel readable.
            # Keep the displayed GID while visible; otherwise use the smallest GID.
            for cam, frame in packet.frames.items():
                visible = {int(p.global_id) for p, _ in drawing if p.camera_id == cam}
                gid = displayed[cam] if displayed[cam] in visible else min(visible, default=None)
                displayed[cam] = gid
                risk = decisions.get((packet.sequence, gid), {})
                camera_row = next((row for row in risk.get('cameras', [])
                                   if int(row['camera_id']) == cam), None)
                panel = None if camera_row is None else panels.get(camera_row['sequence_id'])
                missing = (gid, cam) not in current_slots
                if panel is not None:
                    last_panels[cam, gid] = panel
                elif missing:
                    panel = last_panels.get((cam, gid))
                if panel is None:
                    empty_panels[cam].draw(frame, packet.sequence, reader.frame_count)
                else:
                    panel.draw(frame, packet.sequence - panel.source_start, reader.frame_count,
                               held=missing or (camera_row is not None and not camera_row.get('observed', True)))
            combined = legacy.combine_frames([packet.frames[cam] for cam in reader.camera_ids], display_width)
            if writer is None:
                writer = legacy.make_writer(output_path, reader.fps, (combined.shape[1], combined.shape[0]))
            writer.write(combined)
    finally:
        reader.close()
        if writer is not None:
            writer.release()

