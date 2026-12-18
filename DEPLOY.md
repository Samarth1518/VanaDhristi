# Deploying VanaDrishti

**Live Streamlit Community Cloud Deployment:** https://vanadhristi-samarth.streamlit.app/

## Option A: Streamlit Community Cloud (Active & Free)

1. Push your repository to GitHub (with Git LFS tracking `*.pth` in `.gitattributes`).
2. Visit https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
3. Set Repository (`Samarth1518/VanaDhristi`), Branch (`main`), Main file path (`app/app.py`), Python `3.11`, and click **Deploy**.
4. Use **Manage app → Settings → General → App URL** to customize the subdomain.

---

## Option B: Deploying VanaDrishti to Hugging Face Spaces (Docker / Paid Tier)

This guide walks through deploying the VanaDrishti Streamlit app on **Hugging Face Spaces**.

---

## 1. Recommended Model Choice

Deploy **`efficientnet_b0`** (`models/best.pth`) for CPU Spaces:
- Compact weight size (~16–20 MB) for fast cold starts and low memory usage.
- Fast CPU inference latency compared to heavier backbones like `resnet50` or `convnext_tiny`.

Make sure you have already run `python -m src.compare` locally so `models/best.pth`, `models/class_names.json`, and `models/model_info.json` are populated.

---

## 2. Create the Hugging Face Space

1. Sign in at https://huggingface.co/spaces and click **Create new Space**.
2. Choose:
   - **Space name:** `vanadrishti` (or your preferred name)
   - **License:** `mit` or `apache-2.0`
   - **Space SDK:** **Streamlit**
   - **Hardware:** **CPU basic (2 vCPU, 16 GB RAM) — Free**
   - **Visibility:** Public or Private

---

## 3. Configure `README.md` YAML Header for the Space

Hugging Face Spaces reads metadata from the top of the Space's `README.md`. Prepend this YAML frontmatter to the `README.md` pushed to your Space repository:

```yaml
---
title: VanaDrishti
emoji: 🐾
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: "1.39.0"
python_version: "3.11"
app_file: app/app.py
pinned: false
---
```

---

## 4. Use a CPU-Only `requirements.txt` for Lightweight Builds

On Linux cloud builders, standard PyPI `torch` downloads CUDA libraries (>2 GB). For fast, free CPU Space builds, update the Space's `requirements.txt` to pull CPU-only PyTorch wheels:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.12
streamlit>=1.32.0
pillow>=10.0.0
pandas>=2.0.0
numpy>=1.26.0
plotly>=5.18.0
grad-cam>=1.5.0
opencv-python-headless>=4.8.0
pyyaml>=6.0.1
```

*(Note: Do **not** include `requirements-train.txt` in the deployed Space—it is not needed for inference.)*

---

## 5. Upload Code and Weights via Git LFS

Model `.pth` binaries exceed Git's standard file limit or bloat history, so track `*.pth` with Git LFS:

```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
```

Push the required runtime files to your Space remote:
- `app/app.py`, `app/__init__.py`, and `app/ui/` (theme, effects, components, Plotly forest palette)
- `.streamlit/config.toml`
- `assets/samples/` and `assets/backgrounds/` (sample images + 5 page wallpapers, ~0.9 MB total)
- `src/` (all modules)
- `config.yaml`
- `requirements.txt`
- `models/best.pth`, `models/class_names.json`, `models/model_info.json` (tracked via Git LFS), plus `models/mdv6-yolov10n.onnx` (`9.29 MB`, standard Git)
- `outputs/*/metrics.json`, `outputs/*/confusion_matrix.png`, `outputs/*/training_curves.png` (optional, if you want the **Model Report** page populated online)
- `results/comparison.md`, `results/comparison.png` (optional, for the **Model Report** page)

```bash
git remote add hf https://huggingface.co/spaces/<your-username>/vanadrishti
git add .gitattributes app/ src/ config.yaml requirements.txt models/ results/
git commit -m "Deploy VanaDrishti Streamlit app"
git push hf main
```

Once the Space build completes (usually 2–4 minutes), open the Space URL and verify all 5 pages (`Home`, `Identify`, `Batch and Activity`, `Model Report`, `About and Ethics`).

### Identify Polish Note
- Bounding-box labels use `DejaVuSans.ttf` bundled with `matplotlib` (already in `requirements.txt`) so font sizing and label placement render identically on Streamlit Community Cloud and local machines.
- Grad-CAM overlays in the **All detected animals** grid are computed lazily and cached in `st.session_state` (capped at 32 entries) to keep CPU memory bounded.
