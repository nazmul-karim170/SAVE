"""Local GPU playground for generating new edits with SAVE."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
CLIPS = {
    "Jeep": ("car-turn.yaml", "car-turn.mp4", "a jeep car is moving on the road", (
        "a jeep car is moving on the beach", "a jeep car is moving on the snow",
        "a jeep car is moving on the road, cartoon style", "a sports car is moving on the road",
    )),
    "Skier": ("man-skiing.yaml", "man-skiing.mp4", "a man is skiing", (
        "a man, wearing pink clothes, is skiing at sunset", "a skier is skiing in a snowstorm",
        "a skier is skiing in a watercolor painting", "a person in a blue coat is skiing",
    )),
    "Surfer": ("man-surfing.yaml", "man-surfing_new.mp4", "a man is surfing", (
        "a surfer is riding a wave at sunset", "a surfer is riding a blue wave",
        "a surfer is riding a wave, watercolor style", "a person in a red shirt is surfing",
    )),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--backend-python", default=sys.executable,
                        help="Python executable from the SAVE environment")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    import gradio as gr

    working = ROOT / "runs" / "playground"
    working.mkdir(parents=True, exist_ok=True)

    def change_scene(scene):
        if scene == "Upload a clip":
            return gr.update(visible=True, value=None), "", gr.update(choices=[], value=None)
        _, _, caption, prompts = CLIPS[scene]
        return gr.update(visible=False, value=None), caption, gr.update(choices=list(prompts), value=prompts[0])

    def generate(scene, upload, caption, prompt):
        if not (prompt and prompt.strip() and caption and caption.strip()):
            raise gr.Error("Enter a source caption and a target prompt.")
        if scene == "Upload a clip":
            if not upload or not Path(upload).is_file():
                raise gr.Error("Upload a source video first.")
            config, source = "car-turn.yaml", Path(upload)
        else:
            config, name, _, _ = CLIPS[scene]
            source = ROOT / "data" / name
        if not source.is_file():
            raise gr.Error("The source video file could not be read.")
        out = Path(mkdtemp(prefix="edit-", dir=working))
        command = [args.backend_python, "Edit_Video_SAVE.py", "--config", f"configs/{config}",
                   "--preset", "preview", "--video", str(source), "--source-caption", caption.strip(),
                   "--prompt", prompt.strip(), "--model", args.model, "--output", str(out)]
        log = out / "run.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        samples = sorted((out / "samples").glob("sample-*.gif"),
                         key=lambda path: int(path.stem.split("-")[-1]))
        if result.returncode or not samples:
            raise gr.Error(f"SAVE did not finish. See {log}.")
        return str(source), str(samples[-1]), f"Preview saved in {out}."

    with gr.Blocks(title="SAVE Playground") as demo:
        gr.Markdown("# SAVE local playground\nGenerate an 8-frame preview on your GPU. "
                    "SAVE adapts to each source video before sampling an edit.")
        scene = gr.Dropdown([*CLIPS, "Upload a clip"], value="Jeep", label="Source")
        upload = gr.Video(label="Upload source video", visible=False)
        caption = gr.Textbox(value=CLIPS["Jeep"][2], label="Source caption")
        prompts = CLIPS["Jeep"][3]
        edit = gr.Dropdown(list(prompts), value=prompts[0], allow_custom_value=True, label="Target prompt")
        run = gr.Button("Generate video edit", variant="primary")
        with gr.Row():
            source = gr.Video(label="Original video", interactive=False)
            output = gr.Image(label="SAVE edit", type="filepath", interactive=False)
        status = gr.Textbox(label="Run output", interactive=False)
        scene.change(change_scene, scene, [upload, caption, edit])
        run.click(generate, [scene, upload, caption, edit], [source, output, status], concurrency_limit=1)
    demo.queue(max_size=3).launch(server_name="127.0.0.1", server_port=args.port,
                                  allowed_paths=[str(working), str(ROOT / "data")], share=False)


if __name__ == "__main__":
    main()
