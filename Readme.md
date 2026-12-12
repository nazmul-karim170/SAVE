<h1 align="center">SAVE</h1>
<p align="center">Spectral-shift-aware adaptation of image diffusion models for text-driven video editing</p>
<p align="center">
  <a href="https://nazmul-karim170.github.io/SAVE/">Open the playground</a> ·
  <a href="https://arxiv.org/abs/2305.18670">Paper</a> ·
  <a href="https://save-textguidedvideoediting.github.io/">Project page</a> ·
  <a href="#generate-an-edit">Generate an edit</a>
</p>

[![Animated comparison of an original jeep on a mountain road and SAVE's edited beach scene](docs/media/comparison.gif)](https://nazmul-karim170.github.io/SAVE/)

*Original on the left. SAVE edit on the right. [Watch the MP4](https://nazmul-karim170.github.io/SAVE/media/comparison.mp4).*

SAVE adapts a pretrained image diffusion model to a source video by learning
spectral shifts in attention projections. It uses DDIM inversion of the
source video and samples the edit using a target text prompt.

## Try the examples

The [browser playground](https://nazmul-karim170.github.io/SAVE/) contains
five examples and seven prompt choices from the authors' published gallery.
Compare the original and edited clips on a shared timeline.

| Scene | Recorded edits |
| --- | --- |
| Jeep on a mountain road | Beach drive, night drive |
| Puppy on the grass | Fluffy puppy, turn into a cat |
| Rabbit jumping | Origami rabbit |
| Tiger in the forest | Toy-brick tiger |
| Penguin on the ice | Crochet penguin |

## Generate an edit

### Install SAVE

Use Python 3.10 on a CUDA workstation. The commands below use the save
environment's PyTorch 2.1.2 and CUDA 11.8 wheels.

```bash
git clone https://github.com/nazmul-karim170/SAVE.git
cd SAVE
conda create -y -n save python=3.10
conda activate save
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### Preview a bundled clip

```bash
python Edit_Video_SAVE.py --config configs/car-turn.yaml --preset preview \
  --prompt "a jeep car is moving on the beach" --output runs/jeep-preview
```

The preview uses 8 frames at 256×256 and a shortened adaptation schedule.
Find the generated video previews under `runs/jeep-preview/samples/`.
The default Stable Diffusion v1.5 Diffusers weights are downloaded on first
use. Use `--model /path/to/checkpoint` for a local copy.

To edit another clip, add `--video /path/to/clip.mp4` and
`--source-caption "a description of the original clip"`. Repeat `--prompt`
for more than one target edit. Use the default `paper` preset for the
legacy configuration. If using that preset, install
`xformers==0.0.23.post1` for the matching CUDA build or use `--no-xformers`
if its attention kernel is incompatible with your GPU or input dimensions.

### Launch the local GPU playground

```bash
SAVE_PYTHON="$(command -v python)"
python -m venv .playground-env
.playground-env/bin/python -m pip install -r requirements-playground.txt
.playground-env/bin/python playground.py --backend-python "$SAVE_PYTHON"
```

Open `http://127.0.0.1:7861`. Select a bundled video or upload your own, enter
a source caption, and choose or type the target prompt. The local playground
uses the preview preset and writes each job to `runs/playground/`.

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
