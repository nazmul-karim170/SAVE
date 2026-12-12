"""Optional per-clip spectral-shift adaptation for Qwen-Image 2.1."""

import torch
from torch import nn
from torch.nn import functional as F


class SpectralShift(nn.Module):
    """Add U diag(delta) V^T to a frozen query projection."""

    def __init__(self, projection, rank, generator_seed):
        super().__init__()
        self.projection = projection.requires_grad_(False)
        weight = projection.weight.detach().float()
        rank = min(rank, min(weight.shape))
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(generator_seed)
            u, sigma, v = torch.svd_lowrank(weight.cpu(), q=min(rank + 8, min(weight.shape)), niter=2)
        self.register_buffer("u", u[:, :rank].contiguous().to(projection.weight))
        self.register_buffer("v", v[:, :rank].T.contiguous().to(projection.weight))
        self.register_buffer("sigma", sigma[:rank].clone().to(projection.weight.device))
        self.shift = nn.Parameter(torch.zeros(rank, device=projection.weight.device))

    def forward(self, value):
        shift = torch.maximum(self.shift.float(), -self.sigma.float()).to(value.dtype)
        correction = F.linear(F.linear(value, self.v) * shift, self.u)
        return self.projection(value) + correction

    def penalty(self):
        weights = self.sigma.float() / self.sigma.float().mean().clamp_min(1e-8)
        return (self.shift.square() * weights).mean()


def adapt(pipe, frames, caption, steps, rank, seed, device, dtype):
    """Fit selected query singular values using Qwen's native flow target."""
    for model in (pipe.vae, pipe.text_encoder, pipe.transformer):
        model.eval().requires_grad_(False)

    sample_count = min(4, len(frames))
    selected_frames = [frames[i * len(frames) // sample_count] for i in range(sample_count)]
    from PIL import Image

    with torch.no_grad():
        pipe.text_encoder.to(device)
        embeddings, mask, image_mask = pipe.encode_prompt(caption, device=device)
        pipe.text_encoder.to("cpu")
        pipe.vae.to(device)
        clean = []
        shapes = []
        for frame in selected_frames:
            image = Image.fromarray(frame).convert("RGBA")
            scale = min(1.0, 256.0 / max(image.size))
            width, height = (max(32, round(edge * scale / 32) * 32) for edge in image.size)
            pixels = pipe.image_processor.preprocess(image, height=height, width=width).unsqueeze(2)
            latent = pipe._encode_vae_image(pixels.to(device=device, dtype=dtype), None)
            h, w = latent.shape[-2:]
            clean.append(latent.squeeze(2).flatten(2).transpose(1, 2).contiguous())
            shapes.append([[(1, h, w)]])
        pipe.vae.to("cpu")

    if device.type == "cuda":
        torch.cuda.empty_cache()
    transformer = pipe.transformer
    count = len(transformer.transformer_blocks)
    indices = sorted({count // 3, (2 * count) // 3, count - 1})
    blocks = [transformer.transformer_blocks[i] for i in indices]
    adapters = []
    for i, block in zip(indices, blocks, strict=True):
        adapter = SpectralShift(block.attn.to_q, rank, seed + i)
        block.attn.to_q = adapter
        adapters.append(adapter)
    transformer.to(device)
    # Checkpointing trades additional compute for activation memory.
    transformer.enable_gradient_checkpointing()
    optimizer = torch.optim.Adam([adapter.shift for adapter in adapters], lr=1e-2)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    try:
        for step in range(steps):
            index = step % len(clean)
            target = clean[index]
            noise = torch.randn(target.shape, device=device, dtype=dtype, generator=noise_rng)
            time = torch.rand(1, device=device, generator=noise_rng) * 0.9 + 0.05
            noisy = (target * (1 - time) + noise * time).to(dtype)
            # Qwen represents each 2x2 group of target latents by one image slot.
            target_slots = image_mask.new_ones((image_mask.shape[0], target.shape[1] // 4))
            joint_image_mask = torch.cat((image_mask, target_slots), dim=1)
            prediction = transformer(
                hidden_states=noisy, encoder_hidden_states=embeddings, timestep=time.to(dtype),
                img_shapes=shapes[index], img_mask=joint_image_mask, encoder_hidden_states_mask=mask,
                return_dict=False,
            )[0][:, -target.shape[1]:]
            penalty = torch.stack([adapter.penalty() for adapter in adapters]).mean()
            loss = F.mse_loss(prediction.float(), noise.float() - target.float()) + 1e-3 * penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            print(f"Spectral step {step + 1}/{steps}: loss={loss.item():.5f}", flush=True)
    finally:
        transformer.disable_gradient_checkpointing()
        transformer.to("cpu")
        transformer.eval()
