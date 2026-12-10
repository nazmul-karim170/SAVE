<h1 align="center">SAVE: Spectral-Shift-Aware Adaptation of Image Diffusion Models for Text-driven Video Editing</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2305.18670"><img src="https://img.shields.io/badge/arXiv-2305.18670-b31b1b.svg" alt="arXiv"></a>
  <a href="https://save-textguidedvideoediting.github.io/"><img src="https://img.shields.io/badge/Project-Page-1f6feb.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT"></a>
</p>

<p align="center">
Nazmul Karim*, Umar Khalid*, Mohsen Joneidi, Chen Chen, Nazanin Rahnavard<br>
<sub>* equal contribution · University of Central Florida</sub>
</p>

<p align="center"><a href="https://arxiv.org/abs/2305.18670">Paper</a> · <a href="https://save-textguidedvideoediting.github.io/">Project page</a></p>

<p align="center"><img src="asset/Results.png" width="95%" alt="SAVE editing results"></p>

## TL;DR

SAVE edits a video from a text prompt by adapting a pre-trained text-to-image diffusion model (Stable Diffusion) to that one video.

* It does not fine-tune whole attention matrices. It fine-tunes only a **spectral shift** of the query projections `W^Q`: `W^Q = U Σ V^T` is decomposed once, and only a shift `δ` of the singular values is learned.
* A regularizer `λ Σ_i δ_iᵀ Σ_i δ_i` (λ = 1e-3) keeps the large singular values near the pre-trained spectrum and lets the small ones move to capture fine detail.
* Editing uses DDIM inversion of the input video followed by DDIM sampling with the target prompt. Frame attention is combined with temporal attention, as in Tune-A-Video.

The paper reports about 3 minutes of adaptation per video instead of about 30 minutes for full Tune-A-Video-style tuning (Table 2).

**Patents.** The approach is related to two granted US patents assigned to the UCF Research Foundation: US 12,334,116 B2 (granted Jun 17, 2025) and US 12,770,656 B2 (granted Oct 20, 2026), "Image Diffusion Framework for Text-Guided Video Editing".

## Method

<p align="center"><img src="docs/assets/save_method.svg" width="95%" alt="SAVE method overview"></p>

<p align="center"><img src="asset/Main.png" width="90%" alt="SAVE framework figure from the paper"></p>

## Results (copied from the paper)

**Table 2 (arXiv 2305.18670): quantitative evaluation against state-of-the-art baselines.**

| Method | Frame Consistency (CLIP) | Textual Alignment (CLIP) | Avg Edit Time |
|---|---|---|---|
| CogVideo | 91.25 | 24.40 | N/A |
| Text2LIVE | 92.66 | 26.75 | 35 mins. |
| TAV | 93.89 | 28.86 | 28 mins. |
| Video-P2P | 94.58 | 29.15 | 30 mins. |
| TAV (LoRA) | 93.52 | 28.46 | 17 mins. |
| SAVE w/o Regularizer | 90.35 | 26.15 | 3 mins |
| **SAVE (Ours)** | **94.81** | **29.30** | **3 mins.** |

Qualitative comparison:

<p align="center"><img src="asset/Compare.png" width="95%" alt="Qualitative comparison"></p>

## Installation

These are the repository's existing instructions. They were not re-run for this README.

```bash
conda create -n save python=3.10
conda activate save
pip install torch torchvision          # pick the CUDA build that matches your driver
pip install diffusers==0.11.1          # the code follows the Tune-A-Video code base (diffusers 0.11.x API)
pip install -r requirements.txt        # transformers, accelerate, decord, omegaconf, einops, ...
pip install xformers                   # optional; the configs enable memory-efficient attention
```

## Pre-trained model and data

* **Stable Diffusion v1.5** in diffusers format, e.g. `git clone https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 ckpt/stable-diffusion-v1-5`.
* **Example videos** are bundled in `data/`: `car-turn.mp4`, `man-skiing.mp4` and `man-surfing_new.mp4`.

Each config in `configs/` sets `pretrained_model_path` to an author-specific absolute path. Edit that line, or a copy of the config, so it points to your SD v1.5 folder.

## Usage

```bash
# fine-tune the spectral shifts on one video and render the edits listed in validation_data.prompts
python Edit_Video_SAVE.py --config configs/man-skiing.yaml
python Edit_Video_SAVE.py --config configs/car-turn.yaml
```

Outputs go to `output_dir` from the config (for example `outputs/man-skiing/`). That folder holds the sampled GIFs in `samples/` and the DDIM-inverted latents in `inv_latents/`. To edit your own video, copy a config, then set `train_data.video_path`, `train_data.prompt` (a caption of the input video) and `validation_data.prompts` (the target edits).

Main settings in the configs: 24 frames at 512×512, 500 training steps, DDIM 50 steps, guidance 7.5, and trainable modules `attn1.to_q` and `attn2.to_q`.

## Repository structure

```
Edit_Video_SAVE.py          fine-tuning (spectral shifts + regularizer) and editing entry point
video_utils/models/save.py  SVD-parameterised layers (SVDLinear / SVDConv)
video_utils/models/         inflated 3D UNet, attention blocks (Tune-A-Video based)
video_utils/pipelines/      SAVE video pipeline (DDIM sampling)
video_utils/util.py         DDIM inversion, GIF writer
configs/                    per-video configs
data/                       example videos
asset/                      paper figures
docs/assets/                method diagram
```

## Citation

```bibtex
@article{karim2023save,
  title   = {SAVE: Spectral-Shift-Aware Adaptation of Image Diffusion Models for Text-driven Video Editing},
  author  = {Karim, Nazmul and Khalid, Umar and Joneidi, Mohsen and Chen, Chen and Rahnavard, Nazanin},
  journal = {arXiv preprint arXiv:2305.18670},
  year    = {2023}
}
```

## Acknowledgements

This code builds on [Tune-A-Video](https://github.com/showlab/Tune-A-Video), [Stable Diffusion](https://github.com/CompVis/stable-diffusion) and [Diffusers](https://github.com/huggingface/diffusers).

## License

The code in this repository is released under the MIT License ([`LICENSE`](LICENSE)). The parts derived from Tune-A-Video (Apache-2.0) and Diffusers (Apache-2.0) remain under their original licences. The Stable Diffusion weights are under the CreativeML Open RAIL-M licence.
