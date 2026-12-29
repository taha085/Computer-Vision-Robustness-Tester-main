---
title: Model Robustness Tester
emoji: 🔍
colorFrom: blue
colorTo: red
sdk: streamlit
app_file: app.py
pinned: false
---

# Model Robustness Tester: web app

A Streamlit web app for the Computer Vision Model Robustness Tester project.

* **Try it**: upload a photo (or pick a CIFAR-10 / CIFAR-100 test image), damage it (blur, brightness,
  rotation, noise, or combinations) at severity 0–5, and see how the standard and the robust
  model change their predictions side by side, plus a severity sweep chart.
* **Results**: the real charts and tables from the Colab experiment, with auto-generated key findings.
* **About**: method, severity table, how to read the results, limitations.

## Folder

```
robustness-app/
├── app.py              # the web page
├── inference.py        # model loading and prediction
├── perturbations.py    # the damage functions (same as the main project)
├── requirements.txt
├── models/             # PUT YOUR .pt FILES HERE (see below)
├── results/            # CIFAR-10 charts + CSVs (already included)
├── results_cifar100/   # CIFAR-100 results (optional)
└── results_caltech101/ # PUT YOUR CALTECH-101 RESULTS HERE (including classes.json)
```

## 1. Add your trained models
Unzip `models.zip` (from Colab). Inside its `checkpoints/` folder copy

* `resnet18_cifar10.pt`
* `resnet18_cifar10_robust.pt`

into this project's `models/` folder. If only the first one is there, the app still works
with a single model.

## 2. Run it on your computer
```bash
cd robustness-app
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # first time only; PyTorch is a large download
streamlit run app.py
```
Your browser opens at http://localhost:8501. It runs on a normal CPU, no GPU needed.

The "CIFAR-10 test image" option downloads the dataset (~170 MB) the first time you use it and
needs internet. "Upload a photo" never needs it.

## 3. Put it online (free, public link)
**Hugging Face Spaces**
1. Create an account at huggingface.co, then **New Space**: choose **Streamlit** as the SDK.
2. Open the Space's **Files** tab → **Add file → Upload files**, and upload everything in this
   folder (including `models/*.pt` and `results/`).
3. Wait for the build. Your app gets a public URL.

(Alternative: push the folder to GitHub and deploy it on Streamlit Community Cloud. Model files
over 100 MB need Git LFS.)

## Notes
* The model only knows the 10 CIFAR-10 classes (airplane, automobile, bird, cat, deer, dog,
  frog, horse, ship, truck). A photo of anything else is forced into one of them.
* Photos are cropped to a square and shrunk to 32×32 before testing, like every CIFAR-10 image.


## Caltech-101 version
Put `resnet18_caltech101.pt` and `resnet18_caltech101_robust.pt` into `models/` and the whole Colab results folder (with `classes.json`) into `results_caltech101/`. The app then shows the Caltech-101 version first. Real photos stay at 224x224 for this model.
