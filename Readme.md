<h1 align="center">SAVE</h1>
<p align="center">Spectral-shift-aware adaptation of image diffusion models for text-driven video editing</p>
<p align="center">
  <a href="https://nazmul-karim170.github.io/SAVE/">Open the playground</a> ·
  <a href="https://arxiv.org/abs/2305.18670">Paper</a> ·
  <a href="https://save-textguidedvideoediting.github.io/">Project page</a> ·
  <a href="#generate-an-edit">Generate an edit</a>
</p>

[![Animated comparison of a white jeep and the same jeep repainted yellow by SAVE with Qwen-Image 2.1](docs/media/qwen-jeep-comparison.gif)](https://nazmul-karim170.github.io/SAVE/)

*Original on the left. Qwen-Image 2.1 edit on the right. [Watch the MP4](https://nazmul-karim170.github.io/SAVE/media/qwen-jeep-comparison.mp4).*

The SAVE paper adapts a pretrained image diffusion model to a source video
by learning spectral shifts in attention projections. The paper pipeline
uses DDIM inversion before sampling an edit from the target prompt.

## Try the examples

The [browser playground](https://nazmul-karim170.github.io/SAVE/) contains
five examples with eight prompt choices, including a new Qwen-Image 2.1 edit and seven results from the authors' published gallery.
Compare the original and edited clips on a shared timeline.

| Scene | Recorded edits |
| --- | --- |
| Jeep on a mountain road | Yellow jeep (Qwen-Image 2.1), beach drive, night drive |
| Puppy on the grass | Fluffy puppy, turn into a cat |
| Rabbit jumping | Origami rabbit |
| Tiger in the forest | Toy-brick tiger |
| Penguin on the ice | Crochet penguin |

## Generate an edit

### Install the modern editor

The current playground defaults to [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1).
It conditions new frames on an edited reference from the same shot and uses
motion-aligned blending where the source frames agree. The default preview
keeps the model weights frozen.

Use Python 3.11 or 3.12 and install a PyTorch build compatible with your
CUDA driver. For example, with a CUDA 12.8-capable driver:

```bash
git clone https://github.com/nazmul-karim170/SAVE.git
cd SAVE
python3.12 -m venv .save-modern
source .save-modern/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-modern.txt
```

### Edit a bundled clip or your own video

```bash
python -m modern_save --video data/car-turn.mp4 \
  --prompt "Move the jeep to a coastal road. Keep its movement and camera angle." \
  --out runs/jeep-modern.mp4
```

Qwen downloads approximately 33 GB of model weights on first use. The CUDA
path offloads inactive components to host memory by default. Use
`--model /path/to/checkpoint` for a downloaded copy, and `--max-frames` and
`--stride` to set how much of the clip to process. The output is a silent
MP4. [Qwen's research license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)
limits use to non-commercial research and evaluation. For Apache-licensed
weights, use `--editor flux-klein` to select
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).

For the experimental Qwen spectral variant, add
`--spectral-steps 4 --source-caption "a jeep car is moving on the road"`.
It fits low-rank shifts to selected query projections using Qwen's own
flow-matching objective. Its quality and temporal-consistency trade-offs
need evaluation on a matched video benchmark.

### Launch the local GPU playground

```bash
SAVE_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$SAVE_PYTHON"
```

Open `http://127.0.0.1:7861`. Choose Qwen-Image 2.1 or FLUX.2 Klein, select a
bundled video or upload your own, and enter the target prompt. Each job writes
its preview and log to `runs/playground/`.

### Reproduce the original SAVE method

The paper and the published example clips use the Stable Diffusion v1.5
implementation. Run it in a separate Python 3.10 environment so its legacy
Diffusers dependencies remain isolated.

```bash
conda create -y -n save-paper python=3.10
conda activate save-paper
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python Edit_Video_SAVE.py --config configs/car-turn.yaml --preset preview \
  --prompt "a jeep car is moving on the beach" --output runs/jeep-paper-preview
```

The default `paper` preset retains the original configuration.
Install compatible xFormers for that preset or pass `--no-xformers`.
The `preview` preset uses eight frames at 256×256 and a shorter schedule.
The historical runner also accepts `--video`, `--source-caption`, and `--model`.

## How SAVE works

![SAVE method diagram showing spectral shift adaptation, inversion and text-guided editing](docs/assets/save_method.svg)

The query projection is factorized into singular vectors and values. The
adaptation trains a shift of the singular values with a regularizer on the
shift magnitudes. The [paper](https://arxiv.org/abs/2305.18670) reports the
method, its comparative evaluation, and the original experiments.

## Citation

```bibtex
@article{karim2023save,
  title   = {SAVE: Spectral-Shift-Aware Adaptation of Image Diffusion Models for Text-driven Video Editing},
  author  = {Karim, Nazmul and Khalid, Umar and Joneidi, Mohsen and Chen, Chen and Rahnavard, Nazanin},
  journal = {arXiv preprint arXiv:2305.18670},
  year    = {2023}
}
```

The approach is related to US patents 12,334,116 B2 and 12,770,656 B2,
assigned to the UCF Research Foundation.

SAVE is released under the [MIT License](LICENSE). Parts derived from
[Tune-A-Video](https://github.com/showlab/Tune-A-Video) and
[Diffusers](https://github.com/huggingface/diffusers) retain their upstream
licenses. Stable Diffusion weights have their own license.
