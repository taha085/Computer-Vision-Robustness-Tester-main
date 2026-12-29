"""
app.py — Streamlit web app for the Computer Vision Model Robustness Tester.

Run locally:   streamlit run app.py

Tabs
  1. Try it   : upload a photo (or pick a CIFAR-10 test image), damage it, and watch the
                model(s) change their mind.
  2. Results  : the real charts and tables from the Colab experiment.
  3. About    : how the project works and how to read the results.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import inference as inf
from perturbations import (ALL_TYPES, COMBO_TYPES, PERTURBATION_TYPES, PRETTY_NAMES,
                           SEVERITY_PARAMS, describe, param_label, perturb)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
DATA_DIR = os.path.join(HERE, "data")

st.set_page_config(page_title="Model Robustness Tester", page_icon="🔍", layout="wide")


# --------------------------------------------------------------------------- #
# Cached helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model…")
def get_model(path: str, num_classes: int):
    return inf.load_model(path, num_classes)


@st.cache_resource(show_spinner="Loading the test set (first time it may download ~170 MB)…")
def get_cifar_test(dataset: str):
    from torchvision import datasets
    if dataset == "caltech101":                       # needs the unpacked data next to the app
        from caltech101 import Caltech101Split
        return Caltech101Split(DATA_DIR, train=False)
    cls = datasets.CIFAR100 if dataset == "cifar100" else datasets.CIFAR10
    return cls(root=DATA_DIR, train=False, download=True)


@st.cache_data
def read_csv(folder: str, name: str):
    path = os.path.join(HERE, folder, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def show_probs(title: str, probs: np.ndarray) -> None:
    """Top-3 predictions as labelled progress bars."""
    st.markdown(f"**{title}**")
    for name, p in inf.top_k(probs, 3, CLASSES):
        st.progress(min(max(p, 0.0), 1.0), text=f"{name} — {p:.0%}")


# --------------------------------------------------------------------------- #
# Which version of the project to show (10 or 100 classes)
# --------------------------------------------------------------------------- #
_ready = inf.available_datasets(MODELS_DIR)
_PREFERRED = ["caltech101", "cifar100", "cifar10"]
_options = sorted(_ready, key=_PREFERRED.index) or ["cifar10"]
if len(_options) > 1:
    DATASET = st.sidebar.selectbox("Model version", _options,
                                   format_func=lambda k: inf.DATASETS[k]["label"],
                                   index=0)
else:
    DATASET = _options[0]
CFG = inf.DATASETS[DATASET]
CLASSES = inf.load_class_names(DATASET, HERE)
N_CLASSES = len(CLASSES)
IMG_SIZE = inf.image_size(DATASET)
DS_NAME = {"caltech101": "Caltech-101", "cifar100": "CIFAR-100", "cifar10": "CIFAR-10"}[DATASET]
RESULTS_FOLDER = CFG["results"]
_files = list(CFG["files"].values())

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🔍 Computer Vision Model Robustness Tester")
st.caption(f"How well does an image classifier (ResNet18, fine-tuned on {DS_NAME}) cope when "
           "pictures are blurry, dark, tilted or noisy?")

tab_try, tab_results, tab_about = st.tabs(["🧪 Try it", "📊 Results", "ℹ️ About"])


# --------------------------------------------------------------------------- #
# Tab 1: Try it
# --------------------------------------------------------------------------- #
with tab_try:
    available = inf.available_models(MODELS_DIR, DATASET)
    if not available:
        st.error("No trained models found in the `models/` folder. Copy "
                 "`resnet18_cifar10.pt` (and `resnet18_cifar10_robust.pt`) from the Colab "
                 "`checkpoints/` folder into `models/`, then reload this page. "
                 "The **Results** and **About** tabs work without them.")
    else:
        controls, view = st.columns([1, 2.2], gap="large")

        with controls:
            st.subheader("1. Pick an image")
            _has_data = DATASET != "caltech101" or any(
                os.path.exists(os.path.join(DATA_DIR, n)) for n in ("101_ObjectCategories", "caltech-101.zip"))
            _sources = ["Upload a photo"] + ([f"{DS_NAME} test image"] if _has_data else [])
            source = st.radio("Image source", _sources, label_visibility="collapsed")
            image, true_label = None, None
            if source == "Upload a photo":
                up = st.file_uploader("Photo (png / jpg)", type=["png", "jpg", "jpeg", "webp"])
                if up is not None:
                    image = inf.to_model_image(Image.open(up), IMG_SIZE)
                st.caption(f"The photo is cropped to a square and resized to {IMG_SIZE}×{IMG_SIZE} pixels. "
                           f"The model only knows {N_CLASSES} classes: "
                           + ", ".join(c.replace("_", " ") for c in CLASSES) + ".")
            else:
                _max_n = 9999 if DATASET != "caltech101" else len(get_cifar_test(DATASET)) - 1
                number = st.number_input(f"Test image number (0–{_max_n})", 0, _max_n, 0, step=1)
                try:
                    pil, label = get_cifar_test(DATASET)[int(number)]
                    image, true_label = np.array(pil, dtype=np.uint8), CLASSES[label].replace("_", " ")
                except Exception as exc:  # no internet / download blocked
                    st.warning(f"Could not load {DS_NAME} ({exc}). Use 'Upload a photo' instead.")

            st.subheader("2. Damage it")
            ptype = st.selectbox("Type of damage", ALL_TYPES, format_func=lambda p: PRETTY_NAMES[p],
                                 index=0)
            severity = st.slider("Severity (0 = untouched, 5 = very strong)", 0, 5, 3)
            if severity > 0:
                st.caption(f"Level {severity}: **{param_label(ptype, severity, IMG_SIZE)}**")
            if ptype in COMBO_TYPES:
                st.caption("Combined damage applies both effects at the same level.")
            show_sweep = st.checkbox("Also show the severity sweep (0 → 5)", value=True)

        with view:
            if image is None:
                st.info("👈 Upload a photo or choose a test image to start.")
            else:
                damaged = perturb(image, ptype, severity, np.random.default_rng(42))
                c1, c2 = st.columns(2)
                c1.image(inf.enlarge(image), caption="Original" + (f" (true class: {true_label})"
                                                                    if true_label else ""))
                c2.image(inf.enlarge(damaged), caption=describe(ptype, severity, IMG_SIZE))

                st.subheader("What does the model say?")
                names = list(available)
                cols = st.columns(len(names), gap="large")
                models_loaded = {n: get_model(available[n], N_CLASSES) for n in names}
                for col, name in zip(cols, names):
                    with col:
                        st.markdown(f"##### {name} model")
                        p_clean = inf.predict_probs(models_loaded[name], image)
                        p_bad = inf.predict_probs(models_loaded[name], damaged)
                        show_probs("On the original", p_clean)
                        show_probs(f"After damage ({PRETTY_NAMES[ptype]}, level {severity})", p_bad)
                        changed = int(np.argmax(p_clean)) != int(np.argmax(p_bad))
                        if changed:
                            st.warning("The prediction **changed** (a 'flip').")
                        else:
                            st.success("The prediction stayed the same.")
                if len(names) == 1:
                    st.caption(f"Add `{_files[1]}` to `models/` to compare the "
                               "standard model with the robust one side by side.")

                if show_sweep:
                    st.subheader("Severity sweep")
                    st.caption("How sure is each model about its ORIGINAL answer as the damage "
                               "gets stronger? A line that falls fast means a fragile model.")
                    curves, labels = {}, {}
                    for name in names:
                        curves[name], labels[name] = inf.sweep(models_loaded[name], image, ptype,
                                                               perturb, classes=CLASSES)
                    chart = pd.DataFrame(curves, index=range(6))
                    chart.index.name = "severity"
                    st.line_chart(chart, y_label="probability of the original answer",
                                  x_label="severity level")
                    table = pd.DataFrame(labels, index=[f"level {s}" for s in range(6)]).T
                    st.caption("Predicted class at each level")
                    st.dataframe(table, width="stretch")


# --------------------------------------------------------------------------- #
# Tab 2: Results
# --------------------------------------------------------------------------- #
with tab_results:
    results, summary = read_csv(RESULTS_FOLDER, "results.csv"), read_csv(RESULTS_FOLDER, "summary.csv")
    comparison = read_csv(RESULTS_FOLDER, "comparison.csv")
    if results is None or summary is None:
        st.warning(f"Put the results from the Colab run into the `{RESULTS_FOLDER}/` folder next to `app.py`.")
    else:
        clean = results[results["perturbation"] == "clean"].iloc[0]
        singles = summary[summary["perturbation"].isin(PERTURBATION_TYPES)].reset_index(drop=True)
        worst, best = singles.iloc[0], singles.iloc[-1]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Clean accuracy", f"{clean['accuracy_pct']:.1f}%")
        m2.metric("Weakest against", PRETTY_NAMES[worst["perturbation"]])
        m2.caption(f"loses {worst['mean_drop_pct']:.0f} points of accuracy on average")
        m3.metric("Most robust to", PRETTY_NAMES[best["perturbation"]])
        m3.caption(f"loses only {best['mean_drop_pct']:.0f} points on average")
        if comparison is not None and "Robust training" in comparison.columns:
            seen = comparison[comparison["category"] == "seen in robust training"]
            m4.metric("Robust training gain", f"{seen['delta_Robust training'].mean():+.0f} pts")
            m4.caption("average gain on damage it was trained on")

        st.markdown("#### Key findings")
        brk = worst["break_parameter"] if pd.notna(worst["break_severity"]) else "never"
        s5 = results[(results["severity"] == 5) & results["perturbation"].isin(PERTURBATION_TYPES)]
        s5 = s5.assign(gap=100 * s5["avg_confidence"] - s5["accuracy_pct"]).sort_values("gap")
        over = s5.iloc[-1]
        st.markdown(
            f"- The model scores **{clean['accuracy_pct']:.1f}%** on clean images.\n"
            f"- **{PRETTY_NAMES[worst['perturbation']]}** hurts most: accuracy falls "
            f"{worst['mean_drop_pct']:.0f} points on average and the model 'breaks' "
            f"(≥20-point drop) at level {int(worst['break_severity']) if pd.notna(worst['break_severity']) else '–'}"
            f" ({brk}).\n"
            f"- Under **{PRETTY_NAMES[over['perturbation']]}** at level 5 the model is "
            f"{100 * over['avg_confidence']:.0f}% confident on average but only "
            f"{over['accuracy_pct']:.0f}% accurate: it is **overconfident** when it is wrong.\n"
            f"- Training on damaged images (robust model) helps a lot on damage it saw. Check the "
            f"'held out' row below to see whether that carries over to damage it never saw."
        )

        gallery = {
            "Accuracy vs. severity": ("accuracy_vs_severity.png",
                                      "One line per damage type. Steep = fragile. Bands = 95% confidence."),
            "Accuracy drop heatmap": ("accuracy_drop_heatmap.png",
                                      "Darker red = bigger loss compared with the clean accuracy."),
            "Which damage hurts most": ("perturbation_ranking.png",
                                        "Average accuracy loss over severities 1–5."),
            "Standard vs robust vs defence": ("model_comparison.png",
                                              "Labels under the bars say whether the damage was used in robust training."),
            "Combined damage": ("combined_perturbations.png",
                                "Solid line = combination; dashed = its two parts."),
            "Confidence vs. accuracy": ("confidence_vs_accuracy.png",
                                        "If dashed (confidence) stays above solid (accuracy), the model is overconfident."),
            "Calibration": ("calibration.png",
                            "Right: points below the diagonal mean overconfidence."),
            "Per-class accuracy": ("per_class_accuracy.png", "Which classes break first."),
            "Where mistakes go": ("confusion_matrices.png",
                                  "Clean vs. strongest blur: wrong answers collapse into a few classes."),
            "Failure examples": ("failure_examples.png", "Correct when clean, wrong after damage."),
            "Damage gallery": ("perturbation_grid.png", "One image under every damage and level."),
        }
        st.markdown("#### Charts")
        choice = st.selectbox("Choose a chart", list(gallery))
        fname, caption = gallery[choice]
        img_path = os.path.join(HERE, RESULTS_FOLDER, fname)
        if os.path.exists(img_path):
            st.image(img_path, caption=caption, width="stretch")
        else:
            st.info(f"`{fname}` is not in the results folder.")

        st.markdown("#### Tables")
        t1, t2, t3 = st.tabs(["Ranking", "All conditions", "Robust training comparison"])
        with t1:
            st.dataframe(summary.round(2), width="stretch", hide_index=True)
        with t2:
            st.dataframe(results.round(3), width="stretch", hide_index=True)
        with t3:
            if comparison is not None:
                st.dataframe(comparison.round(1), width="stretch", hide_index=True)
            else:
                st.info("Run the notebook with `--augment --defense` to get this table.")
        report = os.path.join(HERE, RESULTS_FOLDER, "analysis.md")
        if os.path.exists(report):
            with st.expander("Full written analysis"):
                st.markdown(open(report, encoding="utf-8").read())


# --------------------------------------------------------------------------- #
# Tab 3: About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown("""
### What this project does
An image classifier can be excellent on clean test photos and still fail on real-world ones.
This project **damages test images on purpose** (blur, brightness, rotation, noise) at five
increasing strengths, and measures how much the model's accuracy falls.

### How it works
1. **Model:** ResNet18 pretrained on ImageNet, then fine-tuned on CIFAR-10 (10 classes) or CIFAR-100 (100 classes) of 32×32 images. The sidebar switches between the two when both are installed.
2. **Damage:** each type is applied to the original 32×32 image *before* it is enlarged for the model, so it behaves like a bad camera.
3. **Metrics:** accuracy, accuracy drop, average confidence, *flip rate* (how often the prediction changes), and *calibration error* (is the confidence honest?).
4. **Fixes tested:** training a second model on damaged images (*robust training*, with salt & pepper and all combinations held out as a fair test) and a median-filter defence.

### The severity levels
""")
    rows = []
    for p in PERTURBATION_TYPES:
        rows.append({"Damage": PRETTY_NAMES[p], **{f"L{s}": param_label(p, s, IMG_SIZE) for s in range(1, 6)}})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown("""
### How to read the results
- **Steep accuracy line** → fragile to that damage. **Flat line** → robust.
- **Flip rate** can be higher than the accuracy drop, because some flips go from one wrong answer to another.
- **Confidence above accuracy** → the model is overconfident: it doesn't know when it doesn't know.
- Differences smaller than the shaded **confidence bands** may just be luck of the test set.

### Limits to be honest about
- The model only knows its 10 (or 100) classes, so a photo of anything else gets forced into one of them.
- Photos are shrunk to 32×32, which already throws away detail.
- The damage is synthetic (maths), not real camera faults.
- Results use 1,000 test images; use all 10,000 for tighter numbers.
""")
