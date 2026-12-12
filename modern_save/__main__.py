"""Edit a video with a modern image editor and shared temporal references."""

import argparse
from pathlib import Path
from math import sqrt
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from .video import read_frames, scene_cut, stabilize, write_video

MODELS = {
    "qwen21": ("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3", 40),
    "flux-klein": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294", 4),
}
REFERENCE_PROMPT = (
    "The first image is only a reference for the appearance of the edit. "
    "Edit the second image, preserving its composition, pose, and camera angle. "
)


def make_pipe(editor, model, dtype):
    settings = {"dtype": dtype}
    if model is None:
        model, revision, _ = MODELS[editor]
        settings["revision"] = revision
    if editor == "qwen21":
        from diffusers import QwenImage21Pipeline

        pipe = QwenImage21Pipeline.from_pretrained(model, **settings)
        # Diffusers sizes condition images for both the VAE and the VLM.
        # Letting the VLM apply its own minimum again changes the token grid.
        pipe.processor.image_processor.do_resize = False
        return pipe
    from diffusers import Flux2KleinPipeline

    return Flux2KleinPipeline.from_pretrained(model, **settings)


def sequence(frames, edit, prompt, use_reference, strength):
    """Condition on one edited anchor per shot and preserve reliable motion."""
    anchor = None
    previous_source = previous_edit = None
    for frame in frames:
        cut = previous_source is not None and scene_cut(previous_source, frame)
        if cut:
            anchor = None
        source = Image.fromarray(frame)
        if use_reference and anchor is not None:
            raw = edit([anchor, source], REFERENCE_PROMPT + prompt)
        else:
            raw = edit(source, prompt)
        raw = raw.convert("RGB").resize(source.size, Image.Resampling.LANCZOS)
        if anchor is None and use_reference:
            anchor = raw
        result = np.asarray(raw)
        if previous_source is not None and not cut:
            result = stabilize(previous_source, frame, previous_edit, result, strength)
        yield result
        previous_source, previous_edit = frame, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--editor", choices=MODELS, default="qwen21")
    parser.add_argument("--model", help="compatible Hugging Face ID or downloaded model folder")
    parser.add_argument("--resolution", type=int, default=512, help="maximum output edge in pixels")
    parser.add_argument("--stride", type=int, default=2, help="sample every Nth source frame")
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--steps", type=int, help="denoising steps per frame, editor default if omitted")
    parser.add_argument("--no-reference", action="store_true", help="do not condition on the edited anchor")
    parser.add_argument("--temporal-strength", type=float, default=0.28, help="residual blending in [0, 1]")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resident", action="store_true", help="keep all model components on the GPU")
    parser.add_argument("--spectral-steps", type=int, default=0, help="optional Qwen per-clip adaptation steps")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--source-caption", help="caption of the source clip for spectral adaptation")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".mp4" or not args.prompt.strip():
        parser.error("provide a nonempty edit prompt and an MP4 output path")
    if min(args.stride, args.max_frames, args.rank) < 1 or args.resolution < 64:
        parser.error("resolution must be at least 64 and frame counts, stride and rank must be positive")
    steps = MODELS[args.editor][2] if args.steps is None else args.steps
    if steps < 1 or args.spectral_steps < 0 or not 0 <= args.temporal_strength <= 1:
        parser.error("check denoising steps, spectral steps, and temporal strength")
    if args.spectral_steps and (args.editor != "qwen21" or not (args.source_caption or "").strip()):
        parser.error("spectral adaptation requires Qwen-Image 2.1 and a source caption")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA environment, or pass --device cpu for a slow smoke run")

    cv2.setNumThreads(2)
    if args.device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    start = perf_counter()
    frames, fps = read_frames(args.video, args.stride, args.max_frames, args.resolution)
    height, width = frames[0].shape[:2]
    device = torch.device(args.device)
    dtype = torch.bfloat16
    print(f"Loading {args.model or MODELS[args.editor][0]} for {len(frames)} frames at {width}x{height}", flush=True)
    pipe = make_pipe(args.editor, args.model, dtype)
    if args.spectral_steps:
        from .spectral import adapt

        adapt(pipe, frames, args.source_caption.strip(), args.spectral_steps, args.rank, args.seed, device, dtype)
    if device.type == "cuda" and not args.resident:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    count = 0

    def edit(images, prompt):
        nonlocal count
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        kwargs = {"prompt": prompt, "image": images, "width": width, "height": height,
                  "num_inference_steps": steps, "generator": generator}
        if args.editor == "qwen21":
            kwargs["output_resolution"] = round(sqrt(width * height))
        else:
            kwargs["guidance_scale"] = 1.0
        with torch.inference_mode():
            output = pipe(**kwargs).images[0]
        count += 1
        now = perf_counter()
        print(f"Edited {count}/{len(frames)} frames · {now - start:.1f}s elapsed", flush=True)
        return output

    write_video(args.out, sequence(frames, edit, args.prompt.strip(), not args.no_reference,
                                   args.temporal_strength), fps)
    print(f"Saved {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
