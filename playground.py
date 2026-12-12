"""Local GPU playground for generating new edits with SAVE."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
CLIPS = {
    "Jeep": ("car-turn.mp4", (
        "Move the jeep onto a beach road while keeping the camera angle.",
        "Cover the roadside in snow and keep the jeep in motion.",
        "Render the scene as a cartoon, keeping the original composition.",
        "Replace the jeep with a sports car that follows the same path.",
    )),
    "Skier": ("man-skiing.mp4", (
        "Dress the skier in pink and change the lighting to sunset.",
        "Add a snowstorm while keeping the skier and camera angle unchanged.",
        "Render the skiing scene as a watercolor painting.",
        "Change the skier's coat to blue.",
    )),
    "Surfer": ("man-surfing_new.mp4", (
        "Change the lighting to sunset, keeping the surfer and the wave.",
        "Make the wave a deep turquoise.",
        "Render the surfing scene as a watercolor painting.",
        "Change the surfer's shirt to red.",
    )),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Qwen-Image 2.1 checkpoint or Hub ID")
    parser.add_argument("--flux-model", help="FLUX.2 Klein checkpoint or Hub ID")
    parser.add_argument("--backend-python", default=sys.executable,
                        help="Python executable from the modern SAVE environment")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    import gradio as gr

    working = ROOT / "runs" / "playground"
    working.mkdir(parents=True, exist_ok=True)

    def change_scene(scene):
        if scene == "Upload a clip":
            return gr.update(visible=True, value=None), gr.update(choices=[], value=None)
        _, prompts = CLIPS[scene]
        return gr.update(visible=False, value=None), gr.update(choices=list(prompts), value=prompts[0])

    def generate(scene, upload, prompt, editor):
        if not (prompt and prompt.strip()):
            raise gr.Error("Enter a target prompt.")
        if scene == "Upload a clip":
            if not upload or not Path(upload).is_file():
                raise gr.Error("Upload a source video first.")
            source = Path(upload)
        else:
            name, _ = CLIPS[scene]
            source = ROOT / "data" / name
        if not source.is_file():
            raise gr.Error("The source video file could not be read.")
        out = Path(mkdtemp(prefix="edit-", dir=working))
        output = out / "edit.mp4"
        command = [args.backend_python, "-m", "modern_save", "--editor", editor,
                   "--video", str(source), "--prompt", prompt.strip(), "--out", str(output),
                   "--max-frames", "8", "--resolution", "384"]
        model = args.model if editor == "qwen21" else args.flux_model
        if model:
            command.extend(["--model", model])
        if editor == "qwen21":
            command.extend(["--steps", "24"])
        log = out / "run.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode or not output.is_file():
            raise gr.Error(f"SAVE did not finish. See {log}.")
        return str(source), str(output), f"Preview saved in {out}."

    with gr.Blocks(title="SAVE Playground") as demo:
        gr.Markdown("# SAVE local playground\nEdit an 8-frame preview on your GPU. "
                    "The editor reuses an edited reference from the same shot.")
        scene = gr.Dropdown([*CLIPS, "Upload a clip"], value="Jeep", label="Source")
        upload = gr.Video(label="Upload source video", visible=False)
        editor = gr.Dropdown([("Qwen-Image 2.1 (research)", "qwen21"), ("FLUX.2 Klein 4B (Apache 2.0)", "flux-klein")],
                             value="qwen21", label="Image editor")
        prompts = CLIPS["Jeep"][1]
        edit = gr.Dropdown(list(prompts), value=prompts[0], allow_custom_value=True, label="Target prompt")
        run = gr.Button("Generate video edit", variant="primary")
        with gr.Row():
            source = gr.Video(label="Original video", interactive=False)
            output = gr.Video(label="SAVE edit", interactive=False)
        status = gr.Textbox(label="Run output", interactive=False)
        scene.change(change_scene, scene, [upload, edit])
        run.click(generate, [scene, upload, edit, editor], [source, output, status], concurrency_limit=1)
    demo.queue(max_size=3).launch(server_name="127.0.0.1", server_port=args.port,
                                  allowed_paths=[str(working), str(ROOT / "data")], share=False)


if __name__ == "__main__":
    main()
