# SAVE

**Edit a video with a text prompt. Start with Qwen-Image 2.1 or FLUX.2 Klein, or reproduce the paper's spectral adaptation pipeline.**

[Watch the interactive examples](https://nazmul-karim170.github.io/SAVE/) · [Industry applications](#industry-applications) · [Run a video edit](#run-a-video-edit) · [Reproduce the paper](#reproduce-the-paper-method) · [Read the paper](https://arxiv.org/abs/2305.18670)

[![Four matched samples of the original white Jeep and the Jeep repainted yellow with the modern Qwen editor](docs/assets/jeep-qwen-frames.webp)](https://nazmul-karim170.github.io/SAVE/)

*Repaint the white Jeep sunflower yellow while preserving the scene and motion. This recorded Qwen-Image 2.1 run processed four sampled frames. [Watch the MP4](https://nazmul-karim170.github.io/SAVE/media/qwen-jeep-comparison.mp4).*

| Mode | Base model | Per-clip adaptation | Output |
| --- | --- | --- | --- |
| Modern default | [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), research license | Frozen weights by default | MP4 |
| Modern lightweight option | [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache-2.0 | Frozen weights | MP4 |
| Paper pipeline | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), CreativeML Open RAIL-M | Fits spectral shifts to the source clip | GIF previews and adapted pipeline with the `paper` preset |

The browser showcase plays the recorded Qwen repaint and seven published SAVE examples across five clips. The [local playground](#local-gpu-playground) runs new prompts and accepts video uploads.

## Industry applications

SAVE takes an existing clip and a text instruction and returns an edited clip for review. The examples below show three workflows that start with footage from a single camera.

| Workflow | What a team could try | Demo |
| --- | --- | --- |
| Product marketing and e-commerce | Preview a color variant on a moving product with the same source shot and camera motion. | [Yellow Jeep before and after](https://nazmul-karim170.github.io/SAVE/media/qwen-jeep-comparison.mp4) |
| Advertising and film previsualization | Test an alternate time of day or setting on a reference shot during creative review. | [Daytime source](https://nazmul-karim170.github.io/SAVE/media/jeep-night-before.mp4) · [Night concept](https://nazmul-karim170.github.io/SAVE/media/jeep-night-after.mp4) |
| Entertainment and social content | Turn a short wildlife or action clip into a stylized version and review whether the motion still reads clearly. | [Original tiger](https://nazmul-karim170.github.io/SAVE/media/tiger-brick-before.mp4) · [Toy-brick version](https://nazmul-karim170.github.io/SAVE/media/tiger-brick-after.mp4) |

SAVE includes a [FLUX.2 Klein 4B option](#2-download-the-base-weights) with Apache-2.0 weights. The Qwen-Image 2.1 checkpoint requires a separate license for commercial use. [FLUX.2 Klein model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Qwen license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)

## Run a video edit

### 1. Install the modern environment

Use Python 3.11 or 3.12 and a PyTorch build compatible with the NVIDIA driver. This Linux example uses Python 3.12 and PyTorch 2.8 with CUDA 12.8. The CUDA runner offloads inactive model components to host memory by default, so plan for host RAM as well as GPU memory.

```bash
git clone https://github.com/nazmul-karim170/SAVE.git
cd SAVE
python3.12 -m venv .save-modern
source .save-modern/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-modern.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

### 2. Download the base weights

Pick one model and run its command from the repository root. The download is pinned to the checkpoint revision used by the CLI. Qwen takes about 33 GB for the model files and its [license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) limits use to non-commercial research and evaluation.

<details open>
<summary>Qwen-Image 2.1</summary>

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "Qwen/Qwen-Image-2.1",
    revision="d26bb61231c349cf6b7896fa83353113880e1ba3",
    local_dir="weights/qwen-image-2.1",
    allow_patterns=[
        "model_index.json", "LICENSE*", "processor/*", "scheduler/*",
        "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*",
    ],
    max_workers=6,
))
PY
```

</details>

<details>
<summary>FLUX.2 Klein 4B</summary>

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "black-forest-labs/FLUX.2-klein-4B",
    revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
    local_dir="weights/flux2-klein-4b",
    allow_patterns=[
        "model_index.json", "LICENSE*", "scheduler/*",
        "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*",
    ],
    max_workers=6,
))
PY
```

</details>

### 3. Edit the bundled Jeep clip

This command uses the prompt, seed and sampling settings from the figure.

```bash
python -m modern_save --model weights/qwen-image-2.1 \
  --video data/car-turn.mp4 \
  --prompt "Repaint only the white jeep bright sunflower yellow, keep all the windows and tires realistic, and preserve the original scene and movement." \
  --resolution 256 --stride 10 --max-frames 4 --steps 16 --seed 33 \
  --out runs/jeep-qwen.mp4
```

If you downloaded FLUX instead:

```bash
python -m modern_save --editor flux-klein --model weights/flux2-klein-4b \
  --video data/car-turn.mp4 \
  --prompt "Repaint only the white jeep bright sunflower yellow. Preserve the camera angle and background." \
  --resolution 256 --stride 10 --max-frames 4 --steps 4 \
  --out runs/jeep-flux.mp4
```

Replace `--video` and `--prompt` to edit your own video. The output is a silent MP4 built from sampled frames. For a longer run, increase `--max-frames`. Set `--stride 1` to process consecutive source frames. Use `python -m modern_save --help` for the full list of controls.

### Local GPU playground

Install Gradio in a separate environment and point it at the modern SAVE Python executable. Select the editor whose weights you downloaded.

```bash
SAVE_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$SAVE_PYTHON" \
  --model weights/qwen-image-2.1 --flux-model weights/flux2-klein-4b
```

Open [localhost:7861](http://127.0.0.1:7861), select a bundled clip or upload one, and enter an instruction. Each job writes an eight-frame preview and its log to `runs/playground/`.

## How the implementation works

### Modern editor

| Step | What the code does |
| --- | --- |
| Pick an edited reference | Edit the first sampled frame of a shot with Qwen or FLUX. Use that edited frame as a reference for the intended appearance. |
| Edit the rest of the shot | Condition each new edit on the reference and the current source frame, so the source frame still supplies pose and composition. Start a fresh reference when the shot changes. |
| Stabilize the edit | Estimate motion between neighboring source frames and carry the previous edit forward where both flow directions and source colors agree. At unreliable pixels, use the current frame's edit. |

The core loop is in [`modern_save/__main__.py`](modern_save/__main__.py) and the motion checks are in [`modern_save/video.py`](modern_save/video.py). The optional Qwen experiment in [`modern_save/spectral.py`](modern_save/spectral.py) fits small spectral shifts to the clip. Enable it with `--spectral-steps 4 --source-caption "a jeep car is moving on the road"`. The modern pipeline has no matched benchmark against the paper's methods.

### Original SAVE

1. **Adapt to the source clip.** Fit shifts to the singular values in selected attention query projections. The regularizer keeps the largest components closer to the pretrained model while allowing finer components to adjust.
2. **Carry appearance across frames.** Frame attention references the first frame, and temporal attention helps the model follow motion.
3. **Invert and edit.** DDIM inversion maps the clip back to diffusion latents. Sampling from those latents under the target prompt gives the edit a starting point tied to the original video.

The paper pipeline lives in [`Edit_Video_SAVE.py`](Edit_Video_SAVE.py) and [`video_utils/models/save.py`](video_utils/models/save.py).

<details>
<summary>See the original SAVE paper figure</summary>

![Original SAVE paper figure illustrating adaptation of the video diffusion model and text-guided editing](asset/Main.png)

</details>

## Reproduce the paper method

Use a separate Python 3.10 environment with the legacy [requirements](requirements.txt). Download the Diffusers-format Stable Diffusion v1.5 components, including the original UNet weights that the video model loader expects.

```bash
conda create -y -n save-paper python=3.10 pip
conda activate save-paper
python -m pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt

python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    local_dir="weights/stable-diffusion-v1-5",
    allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/pytorch_model.bin",
        "unet/config.json", "unet/diffusion_pytorch_model.bin",
        "vae/config.json", "vae/diffusion_pytorch_model.bin",
        "safety_checker/config.json", "safety_checker/pytorch_model.bin",
    ],
))
PY

python Edit_Video_SAVE.py --config configs/car-turn.yaml --preset preview \
  --model weights/stable-diffusion-v1-5 \
  --prompt "a jeep car is moving on the beach" --output runs/jeep-paper-preview
```

The preview adapts on eight frames at 256×256 and writes GIFs under `runs/jeep-paper-preview/samples/`. For the original repository configuration, change to `--preset paper --no-xformers` or install a compatible xFormers build and use `--preset paper`. Use `--video` and `--source-caption` together to point the adaptation at your own clip.

### Reported results for the original method

Selected results from [Table 2 of the SAVE paper](https://arxiv.org/html/2305.18670#S4.T2), evaluated on the paper's DAVIS clips and edit prompts. Frame consistency and text alignment are CLIP scores. The reported edit times apply to the original experiment.

| Method | Frame consistency ↑ | Text alignment ↑ | Reported average edit time ↓ |
| --- | ---: | ---: | ---: |
| Tune-A-Video | 93.89 | 28.86 | 28 min |
| Video-P2P | 94.58 | 29.15 | 30 min |
| Tune-A-Video with LoRA | 93.52 | 28.46 | 17 min |
| SAVE without regularizer | 90.35 | 26.15 | 3 min |
| **SAVE** | **94.81** | **29.30** | **3 min** |

## Citation

```bibtex
@article{karim2023save,
  title   = {SAVE: Spectral-Shift-Aware Adaptation of Image Diffusion Models for Text-driven Video Editing},
  author  = {Karim, Nazmul and Khalid, Umar and Joneidi, Mohsen and Chen, Chen and Rahnavard, Nazanin},
  journal = {arXiv preprint arXiv:2305.18670},
  year    = {2023}
}
```

The approach is related to US patents 12,334,116 B2 and 12,770,656 B2, assigned to the UCF Research Foundation. SAVE uses the [MIT license](LICENSE). Code derived from [Tune-A-Video](https://github.com/showlab/Tune-A-Video) and [Diffusers](https://github.com/huggingface/diffusers) retains the upstream licenses. Model weights have their own terms.
