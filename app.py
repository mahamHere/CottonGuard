"""CottonGuard demo: upload or photograph a cotton leaf, get a diagnosis and a confidence check.

    python app.py                          # uses results/artifacts, best model
    python app.py --share                  # public link (e.g. from Colab) to open on a phone
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cottonguard.export import TFLiteFeatures
from cottonguard.reporting import nice
from cottonguard.uncertainty import mc_dropout_predict

DISCLAIMER = ("Research prototype for a student project. It can be wrong and is not a "
              "replacement for advice from an agriculture extension worker.")


def load_predictor(artifacts: Path, backbone: str | None = None):
    if backbone is None:
        metrics = json.loads((artifacts.parent / "metrics.json").read_text())
        backbone = metrics["best_model"]
    cfg = json.loads((artifacts / f"{backbone}_config.json").read_text())
    head = np.load(artifacts / f"{backbone}_head.npz")
    feats = TFLiteFeatures(artifacts / f"{backbone}_features_int8.tflite")
    size = cfg["img_size"]

    def predict(img: Image.Image):
        x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
        probs, ent = mc_dropout_predict(feats(x), head["W"], head["b"], cfg["dropout"], cfg["mc_T"])
        probs, ent = probs[0], float(ent[0])
        confident = ent <= cfg["entropy_threshold"]
        return {nice(c): float(p) for c, p in zip(cfg["classes"], probs)}, confident, ent

    return predict, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="results/artifacts")
    ap.add_argument("--backbone", default=None, help="default: best model in metrics.json")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    import gradio as gr

    predict, cfg = load_predictor(Path(a.artifacts), a.backbone)

    def run(img):
        if img is None:
            return {}, "Please upload a photo of one cotton leaf."
        probs, confident, ent = predict(img)
        top = max(probs, key=probs.get)
        if confident:
            msg = f"Most likely: **{top}** ({100 * probs[top]:.0f}%)."
        else:
            msg = ("**Not sure.** The model is uncertain about this photo. Please take a clearer, "
                   "closer photo of a single leaf in good light, or ask an extension worker.")
        return probs, msg + f"\n\n_Uncertainty (entropy): {ent:.2f}_\n\n{DISCLAIMER}"

    with gr.Blocks(title="CottonGuard") as demo:
        gr.Markdown("# CottonGuard\nCotton leaf disease check (offline TensorFlow Lite model).")
        with gr.Row():
            inp = gr.Image(type="pil", label="Cotton leaf photo", sources=["upload", "webcam"])
            with gr.Column():
                out = gr.Label(num_top_classes=3, label="Prediction")
                note = gr.Markdown()
        gr.Button("Check leaf").click(run, inp, [out, note])
    demo.launch(share=a.share)


if __name__ == "__main__":
    main()
