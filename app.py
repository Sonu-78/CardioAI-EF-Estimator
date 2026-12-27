"""Ejection fraction estimator: upload an echocardiogram video, get the predicted EF.

    python app.py            open on this computer
    python app.py --share    also create a temporary public link (needed on Kaggle and Colab)
"""
import argparse
import csv
import html
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from ef_pipeline import CACHE_FRAMES, load_models, read_video, to_gray

AVERAGE = "Average of all models"
ERROR_RANGE = 11   # 95% of test predictions fell within about 11 points

MAX_SPREAD = 10    # warn when models disagree by more than this

CATEGORIES = [  # lower bound, label, meaning, colour
    (50, "Normal range", "EF of 50% or above", "#1b7f5c"),
    (40, "Mildly reduced", "EF of 40 to 49%", "#b26a00"),
    (0, "Reduced", "EF below 40%", "#b3322b"),
]

CSS = """
.gradio-container {--font: system-ui, "Segoe UI", Arial, sans-serif; font-family: var(--font) !important; --body-text-color-subdued: #526077; max-width: 1040px !important; margin: 0 auto !important}
#head h1 {font-size: 1.7rem; margin: 0 0 .25rem}
#head p {margin: 0; color: var(--body-text-color-subdued)}
.card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 22px 24px;
       background: var(--block-background-fill)}
.card h3 {margin: 0 0 4px; font-size: .95rem; font-weight: 600}
.value {font-size: 3.6rem; font-weight: 700; line-height: 1.05; font-variant-numeric: tabular-nums}
.value small {font-size: 1.6rem; font-weight: 600}
.label {font-size: 1.1rem; font-weight: 600}
.quiet {color: var(--body-text-color-subdued); font-size: .92rem}
.bar {position: relative; height: 14px; margin: 38px 0 26px; border-radius: 7px; display: flex; overflow: visible}
.bar span:nth-child(1) {width: 50%; background: #b3322b; opacity: .75; border-radius: 7px 0 0 7px}
.bar span:nth-child(2) {width: 12.5%; background: #e09b2d; opacity: .85}
.bar span:nth-child(3) {width: 37.5%; background: #1b7f5c; opacity: .75; border-radius: 0 7px 7px 0}
.pin {position: absolute; top: -8px; width: 4px; height: 30px; margin-left: -2px; border-radius: 2px;
      background: var(--body-text-color); box-shadow: 0 0 0 2px var(--block-background-fill)}
.tick {position: absolute; top: 20px; transform: translateX(-50%); font-size: .82rem;
       color: var(--body-text-color-subdued)}
.card table {width: 100%; border-collapse: collapse; margin-top: 14px; font-size: .92rem}
.card table, .card tr, .card th, .card td {border: 0 !important}
.card th, .card td {text-align: left; padding: 7px 8px 7px 0; border-bottom: 1px solid var(--border-color-primary) !important}
.card td:last-child, .card th:last-child {text-align: right; font-variant-numeric: tabular-nums}
.dark .gradio-container, .gradio-container.dark {--body-text-color-subdued: #a9b4c4}
.warn {border-left: 4px solid #e09b2d; padding: 10px 14px; margin-top: 14px; font-size: .92rem;
       background: var(--background-fill-secondary); border-radius: 0 8px 8px 0}
"""

EMPTY = """<div class='card'><h3>Estimated ejection fraction</h3>
<p class='quiet'>Upload a video and select <b>Estimate EF</b>. The result will appear here.</p></div>"""

SETUP = """<div class='card'><h3>No trained model found</h3>
<p>Put <code>r3d18_T64_P2_best.pt</code> in the <code>models</code> folder next to <code>app.py</code>, then restart the
app. In Google Drive the file is in <code>My Drive / echonet_project / checkpoints</code>.</p></div>"""

STYLE = dict(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), css=CSS)
OLD_GRADIO = int(gr.__version__.split(".")[0]) < 6  # theme and css moved from Blocks to launch in Gradio 6


def load_reference():
    """Expert EF and notebook prediction for each EchoNet-Dynamic test video, by file name."""
    path = Path(__file__).parent / "test_reference.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["FileName"]: {k: float(v) for k, v in r.items() if k != "FileName"} for r in csv.DictReader(f)}


REFERENCE = load_reference()


def category(ef):
    return next(c for c in CATEGORIES if ef >= c[0])


def preview(gray):
    """Animated preview that every browser can play, whatever the uploaded format."""
    images = [Image.fromarray(f).resize((336, 336), Image.BICUBIC) for f in gray[:CACHE_FRAMES:2]]
    out = tempfile.NamedTemporaryFile(suffix=".gif", delete=False)
    images[0].save(out.name, save_all=True, append_images=images[1:], duration=40, loop=0)
    return out.name


def video_warnings(video):
    n, h, w, _ = video.shape
    notes = []
    if n < CACHE_FRAMES:
        notes.append(f"This video has {n} frames and the model expects at least {CACHE_FRAMES}, "
                     "so the estimate may be less reliable.")
    if (h, w) != (112, 112):
        notes.append(f"This video is {w}×{h}. The model was trained on 112×112 EchoNet-Dynamic videos cropped to the "
                     "heart, so text, borders or a different view can make the estimate wrong.")
    sample = video[:: max(1, n // 10)].astype(np.int16)
    if (sample.max(-1) - sample.min(-1)).mean() > 12:
        notes.append("This video contains a lot of colour. The model expects a greyscale ultrasound "
                     "without colour Doppler.")
    if np.abs(np.diff(sample.mean(-1), axis=0)).mean() < 0.3:
        notes.append("The image barely changes between frames. Check that this is a moving ultrasound video.")
    return notes


def build_app(models):
    by_name = {m.name: m for m in models}
    choices = ([AVERAGE] if len(models) > 1 else []) + list(by_name)

    def run(path, choice):
        if not models:
            return SETUP, None
        if not path:
            raise gr.Error("Upload an echocardiogram video first.")
        try:
            video = read_video(path)
        except ValueError:
            raise gr.Error("This file could not be read as a video. Use an AVI, MP4 or MOV file.")
        used = models if choice == AVERAGE else [by_name[choice]]
        t0 = time.time()
        gray = to_gray(video)
        rows = [(m.name, m.predict(gray)) for m in used]
        ef = float(np.clip(np.mean([v for _, v in rows]), 0, 100))
        seconds = time.time() - t0

        _, label, meaning, colour = category(ef)
        low, high = max(0, ef - ERROR_RANGE), min(100, ef + ERROR_RANGE)
        table = "".join(f"<tr><td>{html.escape(n)}</td><td>{v:.1f}%</td></tr>" for n, v in rows)
        notes = video_warnings(video)
        spread = max(v for _, v in rows) - min(v for _, v in rows)
        if spread > MAX_SPREAD:
            notes.insert(0, f"The models differ by {spread:.0f} points, so this result is unreliable.")
        warns = "".join(f"<div class='warn'>{html.escape(w)}</div>" for w in notes)
        if not all(m.final for m in used):
            warns += ("<div class='warn'>This is an unfinished version of the model. For your final results, add "
                      "<code>r3d18_T64_P2_best.pt</code> to the <code>models</code> folder.</div>")
        reference = ""
        known = REFERENCE.get(Path(path).stem)
        if known:
            reference = (f"<tr><td>Expert measurement (EchoNet-Dynamic test label)</td><td>{known["EF"]:.1f}%</td></tr>"
                         f"<tr><td>Difference</td><td>{ef - known["EF"]:+.1f} points</td></tr>")
            saved = np.mean([known[m.key] for m in used])
            if all(m.final for m in used) and abs(ef - saved) > 1:
                warns += (f"<div class='warn'>Your notebooks predicted {saved:.1f}% for this video. "
                          "Check that the correct checkpoint and video file are in use.</div>")
        pin = min(ef, 80) / 80 * 100
        result = f"""<div class='card'><h3>Estimated ejection fraction</h3>
<div class='value' style='color:{colour}'>{ef:.1f}<small>%</small></div>
<div class='label'>{label} <span class='quiet'>({meaning})</span></div>
<div class='bar'><span></span><span></span><span></span><i class='pin' style='left:{pin:.1f}%'></i>
<b class='tick' style='left:50%'>40</b><b class='tick' style='left:62.5%'>50</b></div>
<p class='quiet'>The true value is most likely between {low:.0f}% and {high:.0f}%. {used[0].error_note},
and low EF tended to be overestimated.</p>{warns}
<table><tr><th>Source</th><th>EF</th></tr>{table}{reference}</table>
<p class='quiet' style='margin:12px 0 0'>Used the first {min(len(video), CACHE_FRAMES)} of {len(video)} frames. Analysed in {seconds:.1f} seconds.</p></div>"""
        return result, preview(gray)

    with gr.Blocks(title="Ejection fraction estimator", **(STYLE if OLD_GRADIO else {})) as demo:
        gr.HTML("<div id='head'><h1>Ejection fraction estimator</h1><p>Upload an apical four-chamber "
                "echocardiogram video to estimate left ventricular ejection fraction (EF).</p></div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                file = gr.File(label="Echocardiogram video (AVI, MP4 or MOV)",
                               file_types=[".avi", ".mp4", ".mov", ".mkv"], type="filepath", height=170)
                choice = gr.Dropdown(choices, value=choices[0] if choices else None, label="Model",
                                     visible=len(choices) > 1)
                button = gr.Button("Estimate EF", variant="primary", interactive=bool(models))
                shown = gr.Image(label="Video preview", interactive=False, height=350)
            with gr.Column(scale=6):
                result = gr.HTML(EMPTY if models else SETUP)
        gr.HTML("<p class='quiet'>For research and education only. This is not a medical device and must not be used "
                "for diagnosis or treatment. Do not upload videos that identify a patient.</p>")
        button.click(run, [file, choice], [result, shown])
        file.clear(lambda: (EMPTY if models else SETUP, None), None, [result, shown])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    models = load_models()
    print("Models:", ", ".join(m.name for m in models) or "none found in the models folder")
    app = build_app(models)
    app.launch(share=args.share, server_port=args.port, **({} if OLD_GRADIO else STYLE))
