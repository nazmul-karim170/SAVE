import numpy as np
from PIL import Image
import torch
from torch import nn

from modern_save.__main__ import REFERENCE_PROMPT, sequence
from modern_save.spectral import SpectralShift
from modern_save.video import read_frames, stabilize, write_video


def test_video_round_trip(tmp_path):
    frame = np.full((64, 96, 3), 100, dtype=np.uint8)
    path = tmp_path / "clip.mp4"
    write_video(path, iter([frame, frame, frame, frame]), 12)
    frames, fps = read_frames(path, stride=2, limit=8, resolution=96)
    assert len(frames) == 2
    assert frames[0].shape == frame.shape
    assert abs(fps - 6) < 0.01


def test_temporal_reference_resets_at_shot_boundary():
    red = np.full((64, 64, 3), (180, 30, 30), dtype=np.uint8)
    blue = np.full((64, 64, 3), (30, 30, 180), dtype=np.uint8)
    prompts = []

    def edit(conditions, prompt):
        prompts.append((type(conditions), prompt))
        return conditions[-1] if isinstance(conditions, list) else conditions

    outputs = list(sequence([red, red, blue], edit, "Change the light", True, 0.4))
    assert len(outputs) == 3
    assert prompts == [(Image.Image, "Change the light"),
                       (list, REFERENCE_PROMPT + "Change the light"),
                       (Image.Image, "Change the light")]


def test_motion_blend_preserves_an_identical_edit():
    original = np.full((64, 64, 3), 100, dtype=np.uint8)
    edited = np.full((64, 64, 3), 170, dtype=np.uint8)
    assert np.array_equal(stabilize(original, original, edited, edited, 0.28), edited)


def test_spectral_shift_starts_at_the_frozen_projection():
    layer = nn.Linear(8, 4, bias=False)
    adapted = SpectralShift(layer, rank=2, generator_seed=0)
    sample = torch.randn(2, 8)
    assert torch.equal(adapted(sample), layer(sample))
    with torch.no_grad():
        adapted.shift.fill_(0.25)
    expected = layer(sample) + (sample @ adapted.v.T * adapted.shift) @ adapted.u.T
    actual = adapted(sample)
    assert torch.allclose(actual, expected, atol=1e-6)
    (actual.square().mean() + adapted.penalty()).backward()
    assert layer.weight.grad is None
    assert torch.isfinite(adapted.shift.grad).all()
