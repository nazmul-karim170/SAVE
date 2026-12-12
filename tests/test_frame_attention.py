import torch

from video_utils.models.attention import FrameAttention


def test_frame_attention_runs_without_xformers():
    layer = FrameAttention(query_dim=8, heads=2, dim_head=4)
    hidden = torch.randn(4, 3, 8, requires_grad=True)
    mask = torch.zeros(4, 1, 6)
    output = layer(hidden, attention_mask=mask, video_length=2)

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
