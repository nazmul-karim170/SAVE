"""Decode sampled video frames and stabilize edits across adjacent frames."""

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def read_frames(path: Path, stride: int, limit: int, resolution: int):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 24.0
        index = 0
        size = None
        while len(frames) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                if size is None:
                    height, width = frame.shape[:2]
                    scale = resolution / max(height, width)
                    size = tuple(max(32, round(edge * scale / 32) * 32) for edge in (width, height))
                resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"Video has no readable frames: {path}")
    return frames, fps / stride


def histogram(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, None, alpha=1.0, norm_type=cv2.NORM_L1)


def scene_cut(previous, current):
    """Detect large appearance changes before reusing an edit reference."""
    return cv2.compareHist(histogram(previous), histogram(current), cv2.HISTCMP_INTERSECT) < 0.48


def stabilize(previous_source, current_source, previous_edit, current_edit, strength):
    """Blend only motion-aligned edit residuals with consistent source pixels."""
    if strength == 0:
        return current_edit
    left = cv2.cvtColor(previous_source, cv2.COLOR_RGB2GRAY)
    right = cv2.cvtColor(current_source, cv2.COLOR_RGB2GRAY)
    settings = (None, 0.5, 3, 17, 3, 5, 1.2, 0)
    backward = cv2.calcOpticalFlowFarneback(right, left, *settings)
    forward = cv2.calcOpticalFlowFarneback(left, right, *settings)
    height, width = left.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    map_x = x + backward[..., 0]
    map_y = y + backward[..., 1]

    def warp(array):
        return cv2.remap(array, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    source = current_source.astype(np.float32)
    warped_source = warp(previous_source.astype(np.float32))
    photometric_error = np.abs(warped_source - source).mean(axis=-1)
    flow_error = np.linalg.norm(backward + warp(forward), axis=-1)
    inside = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    confidence = inside * np.exp(-flow_error / 1.5 - photometric_error / 18.0)
    alpha = (strength * confidence)[..., None]
    residual = warp(previous_edit.astype(np.float32) - previous_source.astype(np.float32))
    blended = (1 - alpha) * current_edit + alpha * (source + residual)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def write_video(path: Path, frames, fps: float):
    if path.suffix.lower() != ".mp4":
        raise ValueError("Output must have an .mp4 extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("." + path.stem + ".partial.mp4")
    try:
        with imageio.get_writer(
            partial, fps=fps, codec="libx264", pixelformat="yuv420p",
            macro_block_size=2, ffmpeg_params=["-movflags", "+faststart"],
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
