
"""Record a baseline, monitor a USB receiver, or compare two recorded videos."""

import argparse
import csv
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import math
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import yaml

MODEL_PATH = Path(r"C:\Users\hp\OneDrive\Desktop\7 semester\Final_Year_Project(part_1)\FYP_Code/best.pt")

DEFAULT_CONFIG = """
class_groups:
  person: [person, people, pedestrian, human]
  vehicle: [vehicle, vehicles, vehical, car, truck, bus, van, motorcycle]
  bag: [bag, bags, backpack, handbag, suitcase, luggage]
detection:
  confidence: {person: 0.35, vehicle: 0.32, bag: 0.22}
  imgsz: 640
  iou: 0.55
  device: auto
  step: 2
  adaptive: true
  max_step: 6
  cpu_threads: 4
baseline:
  interval_seconds: 0.65
  neighbors: 2
  merge_iou: 0.40
alignment:
  width: 480
  features: 500
  ratio: 0.75
  inliers: 16
  inlier_fraction: 0.40
  feature_spread: 0.035
  ransac_pixels: 3.0
  min_scale: 0.45
  max_scale: 2.25
  min_overlap: 0.22
  local_radius: 2
  global_budget: 4
  smoothing: 0.68
  smoothing_max_jump: 0.12
  coverage_margin: 0.035
matching:
  vehicle: {min_iou: 0.22, max_distance: 0.55, min_size_ratio: 0.45, min_hist: 0.35, strong_iou: 0.53}
  bag: {min_iou: 0.16, max_distance: 0.38, min_size_ratio: 0.38, min_hist: 0.30, strong_iou: 0.48}
tracking:
  vote_window: 12
  confirm: 3
  vote_fraction: 0.72
  max_missing: 4
  track_distance: 0.8
  duplicate_distance: 0.32
  duplicate_hist: 0.68
  flow_width: 480
  overlay_max_age: 1.0
runtime:
  output_fps: 25
  camera_width: 1280
  camera_height: 720
  camera_fps: 30
  backend: auto
  obs_camera_names: [obs virtual camera]
  camera_scan_seconds: 3
  reconnect_seconds: 1.0
  bad_frames: 12
  blank_std: 2.0
  timing_seconds: 3
  banner_seconds: 3
  show_missing: false
  beep: true
  event_log: jsonl
"""


# Detection, baseline indexing, registration and comparison
COMPARE = ("vehicle", "bag")


@dataclass
class Object:
    kind: str
    box: np.ndarray
    hist: np.ndarray | None
    identity: tuple | None = None


def valid(frame, threshold):
    return (frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0
            and cv2.cvtColor(frame[::12, ::12], cv2.COLOR_BGR2GRAY).std() >= threshold)


def appearance(frame, box):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    patch = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if not patch.size:
        return np.zeros((18, 8), np.float32)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1)


def similarity(a, b):
    return float(cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT))


class Detector:
    def __init__(self, path, config):
        import torch
        from ultralytics import YOLO

        self.cfg = config["detection"]

        self.device = str(self.cfg["device"])

        if self.device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"

        self.half = (
            self.device.split(",")[0].isdigit()
            or self.device.startswith("cuda")
        )

        if self.device == "cpu":
            torch.set_num_threads(self.cfg["cpu_threads"])

            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        # Load your trained aerial-footage model
        self.model = YOLO(str(path), task="detect")

        names = self.model.names
        print(f"Loaded model classes: {names}", flush=True)

        # Map model classes to surveillance groups
        aliases = {}

        for group, options in config["class_groups"].items():
            for name in [group, *options]:
                label = name.strip().casefold()

                if label in aliases and aliases[label] != group:
                    raise ValueError(
                        f"Conflicting alias: {label}"
                    )

                aliases[label] = group

        self.groups = {
            int(i): aliases[name.strip().casefold()]
            for i, name in names.items()
            if name.strip().casefold() in aliases
        }

        missing = {"person", "vehicle", "bag"} - set(
            self.groups.values()
        )

        if missing:
            raise ValueError(
                f"Missing model classes: {sorted(missing)}. "
                f"Available classes: {names}"
            )

        logging.info(
            "Model mapping: %s | Device: %s | FP16: %s",
            self.groups,
            self.device,
            self.half
        )

    # Only one run() method is kept.
    def run(self, frame):
        ids = list(self.groups)
        thresholds = self.cfg["confidence"]

        # Run trained YOLO model
        result = self.model.predict(
            source=frame,
            imgsz=self.cfg["imgsz"],
            iou=self.cfg["iou"],
            conf=min(
                thresholds[self.groups[i]]
                for i in ids
            ),
            classes=ids,
            device=self.device,
            half=self.half,
            max_det=300,
            verbose=False
        )[0]

        objects = []

        if result.boxes is None or len(result.boxes) == 0:
            return objects

        # Transfer detection results to CPU
        data = result.boxes.data.cpu().numpy()

        for row in data:
            x1, y1, x2, y2, confidence, class_id = row[:6]

            kind = self.groups[int(class_id)]

            # Apply individual class confidence
            if confidence < thresholds[kind]:
                continue

            box = np.array(
                [x1, y1, x2, y2],
                dtype=np.float32
            )

            # Histogram for vehicle and bag comparison
            hist = (
                appearance(frame, box)
                if kind in COMPARE
                else None
            )

            objects.append(
                Object(kind, box, hist)
            )

        return objects


def geometry(a, b):
    sa, sb = np.maximum(a[2:] - a[:2], 1), np.maximum(b[2:] - b[:2], 1)
    area_a, area_b = float(np.prod(sa)), float(np.prod(sb))
    overlap = float(np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))))
    distance = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2) / math.sqrt(max(area_a, area_b))
    return overlap / (area_a + area_b - overlap), float(distance), min(area_a, area_b) / max(area_a, area_b)


def project(points, transform):
    points = np.asarray(points, np.float32)
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(-1, 2)


def corners(box):
    x1, y1, x2, y2 = box
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def map_box(box, transform):
    points = project(corners(box), transform)
    return np.r_[points.min(axis=0), points.max(axis=0)]


def inside(box, shape, margin):
    h, w = shape[:2]
    lower, upper = np.array([w, h]) * margin, np.array([w, h]) * (1 - margin)
    return bool(np.all(box[:2] >= lower) and np.all(box[2:] <= upper))


def one_to_one(edges):
    """Highest-confidence edges first, with exclusive assignments on both sides."""
    used_left, used_right = set(), set()
    for _, left, right in sorted(edges, reverse=True):
        if left not in used_left and right not in used_right:
            used_left.add(left)
            used_right.add(right)
            yield left, right


@dataclass
class Keyframe:
    shape: tuple
    scale: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray
    index: object
    objects: list
    links: dict = field(default_factory=dict)


class Alignment:
    def __init__(self, config):
        self.cfg = config["alignment"]
        self.baseline = config["baseline"]
        self.runtime = config["runtime"]
        self.sift = cv2.SIFT_create(nfeatures=self.cfg["features"])
        self.contrast = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.keys = []
        self.anchor = None
        self.last_good = None
        self.cursor = 0

    def features(self, frame, objects):
        h, w = frame.shape[:2]
        scale = min(1, self.cfg["width"] / w)
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                          (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        sx, sy = gray.shape[1] / w, gray.shape[0] / h
        mask = np.full(gray.shape, 255, np.uint8)
        for obj in objects:
            x1, y1, x2, y2 = np.rint(obj.box * [sx, sy, sx, sy]).astype(int)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
        points, descriptors = self.sift.detectAndCompute(gray, mask)
        if len(points) < self.cfg["inliers"]:
            enhanced_points, enhanced_desc = self.sift.detectAndCompute(self.contrast.apply(gray), mask)
            if len(enhanced_points) > len(points):
                points, descriptors = enhanced_points, enhanced_desc
        return np.diag([sx, sy, 1.0]), np.float32([p.pt for p in points]), descriptors

    def register(self, shape, scale, points, descriptors, key):
        cfg = self.cfg
        if descriptors is None or len(descriptors) < cfg["inliers"]:
            return None
        pairs = key.index.knnMatch(descriptors, k=2)
        unique = {}
        for pair in pairs:
            if len(pair) != 2:
                continue
            match, runner_up = pair
            if match.distance < cfg["ratio"] * runner_up.distance:
                existing = unique.get(match.trainIdx)
                if existing is None or match.distance < existing.distance:
                    unique[match.trainIdx] = match
        good = list(unique.values())
        if len(good) < cfg["inliers"]:
            return None
        src = points[[m.queryIdx for m in good]]
        dst = key.points[[m.trainIdx for m in good]]
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg["ransac_pixels"], maxIters=800)
        if matrix is None or mask is None:
            return None
        count = int(mask.sum())
        if count < cfg["inliers"] or count / len(good) < cfg["inlier_fraction"]:
            return None
        hull = cv2.convexHull(src[mask.ravel().astype(bool)])
        h, w = shape[:2]
        if cv2.contourArea(hull) < cfg["feature_spread"] * h * w * scale[0, 0] * scale[1, 1]:
            return None
        transform = np.linalg.inv(key.scale) @ matrix @ scale
        boundary = corners([0, 0, w, h])
        denominators = np.c_[boundary, np.ones(4)] @ transform[2]
        if np.any(np.abs(denominators) < 1e-6) or np.min(denominators) * np.max(denominators) <= 0:
            return None
        projected = project(boundary, transform)
        if (not np.isfinite(projected).all() or not cv2.isContourConvex(projected)
                or cv2.contourArea(projected, oriented=True) <= 0):
            return None
        kh, kw = key.shape[:2]
        edge_ratios = (np.linalg.norm(np.roll(projected, -1, axis=0) - projected, axis=1)
                       / np.array([w, h, w, h]) * np.array([w / kw, h / kh, w / kw, h / kh]))
        if np.min(edge_ratios) < cfg["min_scale"] or np.max(edge_ratios) > cfg["max_scale"]:
            return None
        area = cv2.contourArea(projected)
        overlap, _ = cv2.intersectConvexConvex(projected, corners([0, 0, kw, kh]))
        if overlap < cfg["min_overlap"] * min(area, kh * kw):
            return None
        return transform, count

    def build(self, path, detector):
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open baseline video: {path}")
        sampled = usable = best_features = 0
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0 else self.runtime["output_fps"]
            step = max(1, round(fps * self.baseline["interval_seconds"]))
            frame_number = 0
            while capture.grab():
                frame_number += 1
                if (frame_number - 1) % step:
                    continue
                sampled += 1
                ok, frame = capture.retrieve()
                if not ok or not valid(frame, self.runtime["blank_std"]):
                    continue
                usable += 1
                # Person boxes are used only as a feature mask. No person enters the inventory.
                objects = detector.run(frame)
                scale, points, descriptors = self.features(frame, objects)
                best_features = max(best_features, len(points))
                if descriptors is None or len(descriptors) < self.cfg["inliers"]:
                    continue
                matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
                matcher.add([descriptors])
                matcher.train()
                objects = [obj for obj in objects if obj.kind in COMPARE]
                key = Keyframe(frame.shape, scale, points, descriptors, matcher, objects)
                current = len(self.keys)
                for i, obj in enumerate(objects):
                    obj.identity = (current, i)
                for j in range(current - 1, max(-1, current - self.baseline["neighbors"] - 1), -1):
                    earlier = self.keys[j]
                    match = self.register(key.shape, scale, points, descriptors, earlier)
                    if match is not None:
                        transform, _ = match
                        key.links[j] = transform
                        earlier.links[current] = np.linalg.inv(transform)
                edges = []
                identities = {}
                for j, transform in key.links.items():
                    for previous in self.keys[j].objects:
                        old_box = map_box(previous.box, np.linalg.inv(transform))
                        right = identities.setdefault(previous.identity, len(identities))
                        for i, obj in enumerate(objects):
                            if obj.kind == previous.kind:
                                iou, _, _ = geometry(obj.box, old_box)
                                if iou >= self.baseline["merge_iou"]:
                                    edges.append((iou, i, right))
                identity_list = list(identities)
                for i, right in one_to_one(edges):
                    objects[i].identity = identity_list[right]
                self.keys.append(key)
                if len(self.keys) % 25 == 0:
                    logging.info("Baseline keyframes indexed: %d", len(self.keys))
        finally:
            capture.release()
        if not self.keys:
            if not usable:
                raise ValueError(f"No usable baseline frames in {path} ({sampled} sampled). "
                                 "Check the camera feed and record the baseline again.")
            raise ValueError(
                f"Baseline alignment needs {self.cfg['inliers']} background features. "
                f"The best of {usable} usable frames had {best_features}. "
                "Record the same scene in good light with sharp, textured background details."
            )
        logging.info("Baseline ready with %d keyframes", len(self.keys))

    def locate(self, frame, objects):
        scale, points, desc = self.features(frame, objects)
        if desc is None:
            return None
        n = len(self.keys)
        local = []
        if self.anchor is not None:
            radius = self.cfg["local_radius"]
            local = sorted(range(max(0, self.anchor - radius), min(n, self.anchor + radius + 1)),
                           key=lambda i: abs(i - self.anchor))
        for candidates in (local, None):
            if candidates is None:
                budget = min(n, self.cfg["global_budget"])
                candidates = [(self.cursor + i) % n for i in range(budget)]
                self.cursor = (self.cursor + budget) % n
                candidates = [i for i in candidates if i not in local]
            best = None
            for i in candidates:
                match = self.register(frame.shape, scale, points, desc, self.keys[i])
                if match is not None and (best is None or match[1] > best[2]):
                    best = i, *match
            if best is not None:
                i, transform, _ = best
                previous = self.last_good
                if previous is not None and i != self.anchor:
                    link = self.keys[self.anchor].links.get(i)
                    previous = link @ previous if link is not None else None
                if previous is not None:
                    h, w = frame.shape[:2]
                    boundary = corners([0, 0, w, h])
                    alpha = self.cfg["smoothing"]
                    measured = project(boundary, transform)
                    prior = project(boundary, previous)
                    jump = np.linalg.norm(measured - prior, axis=1).max()
                    kh, kw = self.keys[i].shape[:2]
                    smoothed = alpha * measured + (1 - alpha) * prior
                    if jump <= self.cfg["smoothing_max_jump"] * math.hypot(kw, kh) and cv2.isContourConvex(smoothed):
                        transform = cv2.getPerspectiveTransform(boundary, smoothed)
                self.anchor, self.last_good = i, transform
                return i, transform
        return None

    def inventory(self, location, frame_shape):
        anchor, to_anchor = location
        key = self.keys[anchor]
        to_live = np.linalg.inv(to_anchor)
        inventory = {}
        sources = [(key, np.eye(3))]
        sources.extend((self.keys[i], np.linalg.inv(transform)) for i, transform in key.links.items())
        for source, source_to_anchor in sources:
            for obj in source.objects:
                # Project once to avoid repeated axis-aligned bounding-box inflation.
                live_box = map_box(obj.box, to_live @ source_to_anchor)
                if inside(live_box, frame_shape, 0):
                    inventory.setdefault(obj.identity, []).append(Object(obj.kind, live_box, obj.hist))
        return list(inventory.values())


def compare(objects, inventory, alignment, location, config):
    decisions = {}
    signatures = {}
    if location is None:
        return decisions, signatures, Counter(), Counter()
    anchor, transform = location
    key = alignment.keys[anchor]
    margin = config["alignment"]["coverage_margin"]
    edges = []
    for i, obj in enumerate(objects):
        mapped = map_box(obj.box, transform)
        for j, alternatives in enumerate(inventory):
            if alternatives[0].kind != obj.kind:
                continue
            rule = config["matching"][obj.kind]
            for old in alternatives:
                iou, distance, ratio = geometry(obj.box, old.box)
                hist = similarity(obj.hist, old.hist)
                if (distance <= rule["max_distance"] and ratio >= rule["min_size_ratio"]
                        and (iou >= rule["strong_iou"]
                             or (iou >= rule["min_iou"] and hist >= rule["min_hist"]))):
                    edges.append((2 * iou + ratio + 0.4 * hist - distance, i, j))
        if inside(mapped, key.shape, margin):
            decisions[i] = "NEW"
            # Express each alert in the anchor and linked keyframes for duplicate suppression.
            signatures[i] = {anchor: mapped}
            signatures[i].update({k: map_box(obj.box, link @ transform) for k, link in key.links.items()})
    seen = set()
    for i, j in one_to_one(edges):
        decisions[i] = "OLD"
        seen.add(j)
    counts = Counter(alternatives[0].kind for alternatives in inventory)
    missing = Counter(alternatives[0].kind for j, alternatives in enumerate(inventory) if j not in seen)
    return decisions, signatures, counts, missing


# Optical flow, track voting and alert deduplication
def flow_gray(frame, width):
    h, w = frame.shape[:2]
    ratio = min(1, width / w)
    size = max(1, round(w * ratio)), max(1, round(h * ratio))
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    return gray, np.float32([size[0] / w, size[1] / h] * 2)


def propagate(boxes, previous, current):
    if not boxes or previous is None or previous[0].shape != current[0].shape:
        return boxes
    gray, scale = previous
    points = []
    for box in boxes:
        x1, y1, x2, y2 = box * scale
        xs = np.linspace(x1, x2, 5)[1:-1]
        ys = np.linspace(y1, y2, 5)[1:-1]
        points.extend((x, y) for y in ys for x in xs)
    points = np.float32(points).reshape(-1, 1, 2)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(gray, current[0], points, None,
                                                winSize=(17, 17), maxLevel=2)
    if moved is None or status is None:
        return boxes
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current[0], gray, moved, None,
                                                winSize=(17, 17), maxLevel=2)
    if back is None or reverse is None:
        return boxes
    ok = (status.ravel().astype(bool) & reverse.ravel().astype(bool)
          & (np.linalg.norm((back - points)[:, 0], axis=1) < 1.5))
    shifts = ((moved - points)[:, 0] / scale[:2]).reshape(-1, 9, 2)
    result = []
    for box, shift, keep in zip(boxes, shifts, ok.reshape(-1, 9)):
        delta = np.median(shift[keep], axis=0) if keep.sum() >= 3 else np.zeros(2)
        result.append(box + np.tile(delta, 2))
    return result


@dataclass
class Track:
    kind: str
    box: np.ndarray
    number: int
    votes: deque
    state: str = "UNKNOWN"
    streak: int = 0
    misses: int = 0
    alerted: bool = False


class Tracker:
    def __init__(self, config):
        self.cfg = config["tracking"]
        self.tracks = []
        self.previous = None
        self.alerts = {}
        self.number = 0

    def update(self, objects, decisions, signatures, gray):
        cfg = self.cfg
        predicted = propagate([t.box for t in self.tracks], self.previous, gray)
        self.previous = gray
        edges = []
        for i, obj in enumerate(objects):
            for j, (track, box) in enumerate(zip(self.tracks, predicted)):
                if obj.kind == track.kind:
                    iou, distance, ratio = geometry(obj.box, box)
                    if distance <= cfg["track_distance"] and ratio >= 0.25:
                        edges.append((iou + ratio * 0.25 - distance, i, j))
        assignments = dict(one_to_one(edges))
        assigned = set(assignments.values())
        for j, track in enumerate(self.tracks):
            if j not in assigned:
                track.box = predicted[j]
                track.misses += 1
                track.streak = 0
        visible, alerts = [], []
        for i, obj in enumerate(objects):
            if i in assignments:
                track = self.tracks[assignments[i]]
                track.box, track.misses = obj.box, 0
            else:
                self.number += 1
                track = Track(obj.kind, obj.box, self.number, deque(maxlen=cfg["vote_window"]))
                self.tracks.append(track)
            visible.append((obj.kind, obj.box, track.state))
            if obj.kind not in COMPARE:
                continue
            vote = decisions.get(i)
            track.streak = track.streak + 1 if vote == "NEW" else 0
            if vote is not None:
                track.votes.append(vote)
                needed = cfg["vote_fraction"] if track.state not in ("UNKNOWN", vote) else 0.5
                if (track.votes.count(vote) / len(track.votes) >= needed
                        and (vote == "OLD" or track.streak >= cfg["confirm"])):
                    track.state = vote
            visible[-1] = obj.kind, obj.box, track.state
            if vote == "NEW" and track.state == "NEW" and not track.alerted:
                if track.streak < cfg["confirm"]:
                    continue
                signature = signatures[i]
                for key, box in signature.items():
                    if any(geometry(box, old)[1] <= cfg["duplicate_distance"]
                           and geometry(box, old)[2] >= 0.4
                           and similarity(obj.hist, hist) >= cfg["duplicate_hist"]
                           for old, hist in self.alerts.get((obj.kind, key), [])):
                        track.alerted = True
                        break
                if not track.alerted:
                    for key, box in signature.items():
                        self.alerts.setdefault((obj.kind, key), []).append((box, obj.hist))
                    track.alerted = True
                    alerts.append((obj.kind, track.number, obj.box))
        self.tracks = [t for t in self.tracks if t.misses <= cfg["max_missing"]]
        return visible, alerts


# Capture, alerts, display, video writing and CLI
ROOT = Path(__file__).resolve().parent
WINDOW = "Quadcopter surveillance"
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Frame:
    seq: int
    time: float
    image: np.ndarray
    generation: int = 0


@dataclass(frozen=True)
class Result:
    frame: Frame
    gray: tuple
    boxes: list
    baseline: Counter
    missing: Counter
    aligned: bool
    hz: float
    latency: float
    step: int
    banner: str
    banner_until: float


class TimedWriter:
    """Resample elapsed wall time (live) or source time (offline) onto CFR ticks."""

    def __init__(self, path, fps):
        self.path, self.fps = path, fps
        self.writer = None
        self.last = None
        self.count = 0

    def push(self, image, seconds):
        target = math.floor(max(0, seconds) * self.fps + 1e-6)
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = image.shape[:2]
            self.size = w - w % 2, h - h % 2
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, self.size)
            if not self.writer.isOpened():
                raise OSError(f"Cannot write MP4: {self.path}")
        if image.shape[1::-1] != self.size:
            image = cv2.resize(image, self.size)
        while self.count < target:
            self.writer.write(self.last if self.last is not None else image)
            self.count += 1
        if self.count == target:
            self.writer.write(image)
            self.count += 1
        self.last = image

    def close(self):
        if self.writer is not None:
            self.writer.release()
            if self.count:
                logging.info("Saved %s | %d frames | %.2fs", self.path, self.count, self.count / self.fps)


class AlertSink:
    def __init__(self, folder, config):
        self.folder, self.cfg = folder, config["runtime"]
        self.queue = Queue()
        self.worker = Thread(target=self.run, name="alert-io")
        self.worker.start()

    def submit(self, packet, kind, number, box, image):
        now = datetime.now().astimezone()
        event = {"timestamp": now.isoformat(timespec="milliseconds"), "video_seconds": round(packet.time, 3),
                 "class": kind, "track": number, "box": np.rint(box).astype(int).tolist(),
                 "snapshot": f"{now:%Y%m%d_%H%M%S}_{kind}_{uuid4().hex[:10]}.jpg"}
        self.queue.put((event, image))

    def run(self):
        while (item := self.queue.get()) is not None:
            event, image = item
            logging.warning("NEW %s | %s | box %s", event["class"].upper(), event["timestamp"], event["box"])
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".jpg", image)
                if not ok:
                    raise OSError("JPEG encoding failed")
                (self.folder / event["snapshot"]).write_bytes(encoded.tobytes())
            except (OSError, cv2.error):
                logging.exception("Alert snapshot failed")
                event["snapshot"] = None
            try:
                mode = self.cfg["event_log"]
                if mode in ("jsonl", "csv"):
                    path = self.folder / f"events.{mode}"
                    with path.open("a", encoding="utf-8", newline="") as handle:
                        if mode == "jsonl":
                            handle.write(json.dumps(event) + "\n")
                        else:
                            writer = csv.DictWriter(handle, fieldnames=list(event))
                            if handle.tell() == 0:
                                writer.writeheader()
                            writer.writerow(event)
            except OSError:
                logging.exception("Alert event log failed")
            if self.cfg["beep"]:
                try:
                    import winsound
                    winsound.Beep(1400, 200)
                except (ImportError, RuntimeError):
                    print("\a", end="", flush=True)

    def close(self):
        self.queue.put(None)
        self.worker.join()


class Engine:
    def __init__(self, config, detector, alignment, sink):
        self.config, self.detector, self.alignment, self.sink = config, detector, alignment, sink
        self.tracker = Tracker(config)
        self.generation = None
        self.prev_start = None
        self.last_log = 0
        self.hz = self.work = 0.0
        self.counts = Counter()
        self.banner, self.banner_until = "", 0

    def process(self, packet, step):
        start = perf_counter()
        if self.generation != packet.generation:
            self.generation = packet.generation
            self.tracker.tracks.clear()
            self.tracker.previous = None
            self.alignment.last_good = None
        frame = packet.image
        objects = self.detector.run(frame)
        detected = perf_counter()
        location = self.alignment.locate(frame, objects)
        inventory = self.alignment.inventory(location, frame.shape) if location is not None else []
        aligned = perf_counter()
        decisions, signatures, counts, missing = compare(objects, inventory, self.alignment,
                                                          location, self.config)
        if location is not None:
            self.counts = counts
        gray = flow_gray(frame, self.config["tracking"]["flow_width"])
        boxes, alerts = self.tracker.update(objects, decisions, signatures, gray)
        if alerts:
            self.banner = "ALERT: " + " + ".join(f"NEW {kind.upper()}" for kind in dict.fromkeys(a[0] for a in alerts))
            self.banner_until = packet.time + self.config["runtime"]["banner_seconds"]
            for kind, number, box in alerts:
                snapshot = frame.copy()
                draw_boxes(snapshot, [(kind, box, "NEW")])
                self.sink.submit(packet, kind, number, box, snapshot)
        end = perf_counter()
        self.work = 0.8 * self.work + 0.2 * (end - start) if self.work else end - start
        if self.prev_start is not None:
            hz = 1 / max(0.001, start - self.prev_start)
            self.hz = 0.8 * self.hz + 0.2 * hz if self.hz else hz
        self.prev_start = start
        if end - self.last_log >= self.config["runtime"]["timing_seconds"]:
            self.last_log = end
            logging.info("YOLO %.1f ms | SIFT/search %.1f ms | match/track %.1f ms | %.1f Hz | step %d | key %s",
                         (detected - start) * 1000, (aligned - detected) * 1000, (end - aligned) * 1000,
                         self.hz, step, location[0] if location is not None else "unavailable")
        return Result(packet, gray, boxes, self.counts, missing, location is not None, self.hz,
                      (end - start) * 1000, step, self.banner, self.banner_until)


@dataclass(frozen=True)
class CameraSource:
    index: int
    backend: int
    name: str
    priority: int


def camera_candidates(index, config):
    """Prefer OBS/USB receiver; automatically fall back to the laptop webcam."""
    backend = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[config["backend"]]
    if index is not None:
        logging.warning("Manual camera index %s requested; automatic source selection is disabled.", index)
        return [CameraSource(index, backend, f"manual camera {index}", 0)]

    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError as exc:
        raise RuntimeError(
            "Camera auto-detection needs cv2-enumerate-cameras. Install it with: "
            "py -m pip install cv2-enumerate-cameras"
        ) from exc

    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if backend == cv2.CAP_ANY and sys.platform == "win32" else (backend,)
    found = []
    seen = set()
    obs_hints = [str(x).casefold() for x in config.get("obs_camera_names", ["obs virtual camera"])]
    external_hints = ("usb", "capture", "hdmi", "easycap", "uvc", "video grabber", "av to usb")
    internal_hints = ("integrated", "built-in", "builtin", "internal", "laptop", "facetime", "hd webcam")

    for api in backends:
        try:
            devices = enumerate_cameras(api)
        except Exception:
            logging.exception("Could not enumerate cameras with backend %s", api)
            continue
        for device in devices:
            name = str(device.name or f"Camera {device.index}")
            folded = name.casefold()
            key = (int(device.index), int(getattr(device, "backend", api)))
            if key in seen:
                continue
            seen.add(key)
            if any(hint in folded for hint in obs_hints):
                priority = 0       # OBS Virtual Camera
            elif any(hint in folded for hint in external_hints):
                priority = 1       # USB video receiver / capture card
            elif any(hint in folded for hint in internal_hints):
                priority = 2       # Laptop's built-in camera
            else:
                priority = 1       # Unknown camera: try before built-in camera
            found.append(CameraSource(int(device.index), int(getattr(device, "backend", api)), name, priority))

    found.sort(key=lambda item: (item.priority, item.index))
    if not found:
        raise RuntimeError(
            "No camera devices were detected. Connect the USB video receiver/capture card, "
            "or check that the laptop camera is enabled. Then install/update cv2-enumerate-cameras."
        )
    logging.info("Detected camera sources (preferred first): %s", "; ".join(
        f"{item.name} [index {item.index}]" for item in found))
    return found


class LivePipeline:
    def __init__(self, camera, config, engine):
        self.camera, self.cfg, self.engine = camera, config, engine
        self.stop, self.ready = Event(), Event()
        self.started = perf_counter()
        self.frame = self.result = self.error = None
        self.signal = False
        self.capture_fps = config["runtime"]["camera_fps"]
        self.threads = [Thread(target=self.guard, args=(self.capture,), daemon=True, name="capture")]
        if engine is not None:
            self.threads.append(Thread(target=self.guard, args=(self.process,), daemon=True, name="vision"))

    def guard(self, operation):
        try:
            operation()
        except Exception as exc:
            self.error = exc
            self.stop.set()

    def capture(self):
        cfg = self.cfg["runtime"]
        seq = generation = 0
        while not self.stop.is_set():
            sources = camera_candidates(self.camera, cfg)
            switch = False
            for source in sources:
                if self.stop.is_set():
                    break
                generation += 1
                camera = cv2.VideoCapture()
                try:
                    if not camera.open(source.index, source.backend):
                        continue
                    for prop, value in [(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera_width"]),
                                        (cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera_height"]),
                                        (cv2.CAP_PROP_FPS, cfg["camera_fps"]),
                                        (cv2.CAP_PROP_BUFFERSIZE, 1)]:
                        camera.set(prop, value)
                    bad = 0
                    previous_time = None
                    next_scan = perf_counter() + cfg["camera_scan_seconds"]
                    known_receivers = {item.name for item in sources if item.priority == 0}
                    while not self.stop.is_set() and bad < cfg["bad_frames"]:
                        ok, image = camera.read()
                        if ok and valid(image, cfg["blank_std"]):
                            if previous_time is None:
                                logging.info("Camera selected: %s (index %s)", source.name, source.index)
                            bad = 0
                            seq += 1
                            stamp = perf_counter() - self.started
                            if previous_time is not None and 0.005 <= stamp - previous_time <= 0.5:
                                self.capture_fps = 0.9 * self.capture_fps + 0.1 / (stamp - previous_time)
                            previous_time = stamp
                            self.frame = Frame(seq, stamp, image, generation)
                            self.signal = True
                            self.ready.set()
                            if self.camera is None and source.priority > 0 and perf_counter() >= next_scan:
                                next_scan = perf_counter() + cfg["camera_scan_seconds"]
                                receivers = {item.name for item in camera_candidates(None, cfg) if item.priority == 0}
                                if receivers - known_receivers:
                                    switch = True
                                    break
                                known_receivers = receivers
                        else:
                            bad += 1
                            self.signal = False
                            self.stop.wait(0.03)
                except cv2.error:
                    logging.exception("Camera %s read/open failed", source.name)
                finally:
                    camera.release()
                    self.signal = False
                if switch:
                    break
                if not self.stop.is_set():
                    logging.warning("Camera %s signal unavailable, trying next source", source.name)
            if not switch and not self.stop.is_set():
                self.stop.wait(cfg["reconnect_seconds"])

    def process(self):
        config = self.cfg["detection"]
        last = 0
        step = config["step"]
        while not self.stop.is_set():
            self.ready.wait(0.1)
            self.ready.clear()
            packet = self.frame
            if not self.signal or packet is None or packet.seq - last < step:
                continue
            last = packet.seq
            self.result = self.engine.process(packet, step)
            if config["adaptive"]:
                needed = math.ceil(self.engine.work * self.capture_fps)
                step = max(config["step"], min(config["max_step"], needed))

    def close(self):
        self.stop.set()
        self.ready.set()
        for thread in reversed(self.threads):
            thread.join(timeout=2 if thread.name == "capture" else None)


class Overlay:
    def __init__(self, config):
        self.cfg = config
        self.result = None
        self.gray = None
        self.boxes = []
        self.seq = None

    def draw(self, packet, result, now, fps, signal=True, offline=False, capture_fps=None):
        image = packet.image.copy()
        usable = (signal and result is not None and result.frame.generation == packet.generation
                  and 0 <= packet.time - result.frame.time <= self.cfg["tracking"]["overlay_max_age"])
        if usable:
            if self.result is not result:
                self.result, self.gray, self.boxes = result, result.gray, result.boxes
                self.seq = result.frame.seq
            if packet.seq != self.seq:
                gray = flow_gray(packet.image, self.cfg["tracking"]["flow_width"])
                boxes = propagate([box for _, box, _ in self.boxes], self.gray, gray)
                self.boxes = [(kind, moved, state) for (kind, _, state), moved in zip(self.boxes, boxes)]
                self.gray, self.seq = gray, packet.seq
            draw_boxes(image, self.boxes)
        else:
            self.result = None
        live = Counter(kind for kind, _, _ in self.boxes) if usable else Counter()
        new = Counter(kind for kind, _, state in self.boxes if state == "NEW") if usable else Counter()
        lines = [f"People (live): {live['person'] if usable else '-'}"]
        for kind in COMPARE:
            base = result.baseline[kind] if usable and result.aligned else "-"
            missing = (f" | Missing {result.missing[kind]}"
                       if usable and result.aligned and self.cfg["runtime"]["show_missing"] else "")
            live_count = live[kind] if usable else "-"
            new_count = new[kind] if usable else "-"
            lines.append(f"{kind.title()}s: baseline {base} | live {live_count} | NEW {new_count}{missing}")
        status = "aligned" if usable and result.aligned else "searching"
        if not signal:
            status = "signal lost / reconnecting" if not offline else "invalid source frame"
        if usable:
            latency = result.latency if offline else max(0, (now - result.frame.time) * 1000)
            metric = f"{'Source' if offline else 'Display'} {fps:.1f} FPS | vision {result.hz:.1f} Hz | {latency:.0f} ms | step {result.step}"
        else:
            metric = f"{'Source' if offline else 'Display'} {fps:.1f} FPS | waiting for fresh detections"
        if capture_fps is not None and signal:
            metric += f" | input {capture_fps:.0f} FPS"
        for i, line in enumerate([*lines, f"Alignment: {status}", metric]):
            text(image, line, 8, 20 + i * 20)
        if result is not None and now <= result.banner_until and result.banner:
            text(image, result.banner, 8, 134, (0, 0, 220))
        return image


def text(image, label, x, y, background=(24, 24, 24)):
    image_width = image.shape[1]
    scale = min(0.55, image_width / 950)
    width, height = cv2.getTextSize(label, FONT, scale, 1)[0]
    if width + 8 > image_width and image_width > 8:
        scale *= (image_width - 8) / width
        width, height = cv2.getTextSize(label, FONT, scale, 1)[0]
    x = min(x, max(0, image_width - width - 8))
    cv2.rectangle(image, (x, y - height - 4), (x + width + 8, y + 4), background, -1)
    cv2.putText(image, label, (x + 4, y), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_boxes(image, boxes):
    h, w = image.shape[:2]
    for kind, box, state in boxes:
        x1, y1, x2, y2 = np.clip(np.rint(box), 0, [w - 1, h - 1, w - 1, h - 1]).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        if kind == "person":
            label, color = "person", (220, 140, 0)
        elif state == "OLD":
            label, color = f"OK: {kind}", (0, 175, 0)
        elif state == "NEW":
            label, color = f"NEW {kind.upper()}", (0, 0, 230)
        else:
            label, color = f"{kind} | checking", (110, 110, 110)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text(image, label, x1, max(14, y1 - 5), color)


def quit_requested(image, headless):
    if headless:
        return False
    cv2.imshow(WINDOW, image)
    key = cv2.waitKey(1) & 255
    return key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def run_live(args, config, engine, writer):
    pipeline = LivePipeline(args.live, config, engine)
    overlay = Overlay(config)
    period = 1 / writer.fps
    deadline = perf_counter()
    prev = origin = None
    last_log = deadline
    fps = 0.0
    placeholder = np.zeros((360, 640, 3), np.uint8)
    for thread in pipeline.threads:
        thread.start()
    try:
        while not pipeline.stop.is_set():
            start = perf_counter()
            if prev is not None:
                fps = 0.9 * fps + 0.1 / max(0.001, start - prev)
            prev = start
            now = start - pipeline.started
            packet = pipeline.frame
            connected = (packet is not None and pipeline.signal
                         and now - packet.time <= config["runtime"]["reconnect_seconds"])
            if packet is None:
                image = placeholder.copy()
                source = "OBS Virtual Camera" if args.live is None else f"camera {args.live}"
                text(image, f"Waiting for {source} | Q / Esc to exit", 8, 22)
                rendered = written = perf_counter()
            else:
                if engine is not None:
                    result = pipeline.result
                    if result is not None and result.frame.seq > packet.seq:
                        packet = pipeline.frame
                    image = overlay.draw(packet, result, now, fps, connected, capture_fps=pipeline.capture_fps)
                else:
                    image = packet.image
                rendered = perf_counter()
                if origin is None:
                    origin = now
                writer.push(image, now - origin)
                written = perf_counter()
            preview = image
            if packet is not None and engine is None:
                preview = image.copy()
                text(preview, f"{'REC' if connected else 'SIGNAL LOST'} | {fps:.1f} FPS | Q / Esc to exit", 8, 22)
            if quit_requested(preview, args.headless):
                break
            if start - last_log >= config["runtime"]["timing_seconds"]:
                last_log = start
                logging.info("Preview %.1f FPS | input %.1f FPS | overlay/flow %.1f ms | encode %.1f ms | signal %s",
                             fps, pipeline.capture_fps if connected else 0,
                             (rendered - start) * 1000, (written - rendered) * 1000, connected)
            deadline = max(deadline + period, perf_counter())
            pipeline.stop.wait(max(0, deadline - perf_counter()))
        if pipeline.error is not None:
            raise pipeline.error
    finally:
        pipeline.close()


def run_offline(args, config, engine, writer, capture):
    overlay = Overlay(config)
    result = image = None
    seq = 0
    last_detection = -config["detection"]["step"]
    generation = 0
    interrupted = False
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        now = seq / writer.fps
        good = valid(frame, config["runtime"]["blank_std"])
        if good:
            if interrupted:
                generation += 1
                interrupted = False
            packet = Frame(seq, now, frame, generation)
            if seq - last_detection >= config["detection"]["step"]:
                result = engine.process(packet, config["detection"]["step"])
                last_detection = seq
            image = overlay.draw(packet, result, now, writer.fps, offline=True)
        else:
            interrupted = True
            image = image.copy() if image is not None else np.zeros_like(frame)
            text(image, "Invalid source frame", 8, 22)
        writer.push(image, now)
        seq += 1
        if quit_requested(image, args.headless):
            break
    if not seq:
        raise ValueError(f"No decodable frames in {args.test}")


def choose_mode():
    modes = {"1": "record", "2": "monitor"}
    print("\n1. Day 1 - Baseline recording")
    print("2. Day 2 - Live compare")
    while True:
        choice = input("Select 1 or 2 and press Enter: ").strip()
        if choice in modes:
            return modes[choice]
        print("Please enter 1 or 2.")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("record", "monitor", "offline"),
                        help="Operation mode. Run with no arguments in a terminal to choose Day 1 or Day 2.")
    parser.add_argument("--baseline", type=Path, default=ROOT / "Day1" / "baseline.mp4",
                        help="Day 1 baseline video (default: Day1/baseline.mp4)")
    parser.add_argument("--test", type=Path, help="Day 2 input video for offline mode")
    parser.add_argument("--live", type=int, help="Force a camera index; otherwise auto-select receiver/OBS and fall back to laptop camera")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--config", type=Path, help="Optional YAML override for the embedded configuration")
    parser.add_argument("--output", type=Path, default=ROOT / "Day2" / "day2_output.mp4")
    parser.add_argument("--alerts", type=Path, default=ROOT / "Day2" / "alerts")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--conf", type=float, help="Override all three class confidence thresholds")
    parser.add_argument("--iou", type=float, help="YOLO NMS IoU threshold")
    args = parser.parse_args()
    if args.mode is None:
        args.mode = choose_mode() if len(sys.argv) == 1 and sys.stdin.isatty() else "monitor"
    if args.mode == "offline" and not args.test:
        parser.error("--mode offline requires --test")
    if args.mode != "record":
        for source in [args.baseline, args.test, args.model]:
            if source and args.output.resolve() == source.resolve():
                parser.error("--output must differ from the input paths")
    elif args.baseline.resolve() == args.model.resolve():
        parser.error("Baseline output must differ from the model path")
    return args


def main():
    try:
        args = cli()
    except (EOFError, KeyboardInterrupt):
        print("\nMode selection cancelled.")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    writer = sink = capture = None
    try:
        settings = args.config.read_text(encoding="utf-8") if args.config else DEFAULT_CONFIG
        config = yaml.safe_load(settings)
        cfg = config["detection"]
        for name in ("device", "imgsz", "step", "iou"):
            if getattr(args, name) is not None:
                cfg[name] = getattr(args, name)
        if args.conf is not None:
            cfg["confidence"] = dict.fromkeys(cfg["confidence"], args.conf)
        if (min(cfg["step"], cfg["imgsz"], cfg["cpu_threads"], config["runtime"]["output_fps"]) <= 0
                or not all(0 < value <= 1 for value in [cfg["iou"], *cfg["confidence"].values()])):
            raise ValueError("FPS, step and image size must be positive. Confidence and IoU must be in (0, 1].")
        cv2.setNumThreads(max(1, min(2, cfg["cpu_threads"])))
        fps = config["runtime"]["output_fps"]
        if args.mode == "record":
            if args.baseline.exists():
                raise ValueError(f"Baseline already exists: {args.baseline}. Choose another --baseline path.")
            writer = TimedWriter(args.baseline, fps)
            run_live(args, config, None, writer)
        else:
            if not args.baseline.is_file():
                raise ValueError(
                    f"Baseline video not found: {args.baseline.resolve()}. "
                    "Record it with --mode record, or pass an existing video with --baseline."
                )
            for path in [args.model] + ([args.test] if args.mode == "offline" else []):
                if not path.is_file():
                    raise ValueError(f"File not found: {path.resolve()}")
            if args.mode == "offline":
                capture = cv2.VideoCapture(str(args.test))
                if not capture.isOpened():
                    raise ValueError(f"Cannot open offline video: {args.test}")
                source_fps = capture.get(cv2.CAP_PROP_FPS)
                if math.isfinite(source_fps) and source_fps > 0:
                    fps = source_fps
            detector = Detector(args.model, config)
            alignment = Alignment(config)
            alignment.build(args.baseline, detector)
            writer = TimedWriter(args.output, fps)
            sink = AlertSink(args.alerts, config)
            engine = Engine(config, detector, alignment, sink)
            if args.mode == "offline":
                run_offline(args, config, engine, writer, capture)
            else:
                run_live(args, config, engine, writer)
        return 0
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, cv2.error, yaml.YAMLError):
        logging.exception("Surveillance stopped")
        return 1
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
