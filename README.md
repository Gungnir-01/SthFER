# SthFER — Facial Expression Recognition Research Workspace

![Task](https://img.shields.io/badge/task-facial%20expression%20recognition-2a9d8f)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)
![Repository license](https://img.shields.io/badge/repository%20license-MIT-green)

A PyTorch research workspace for **seven-class facial expression recognition (FER)** on FER2013. The repository contains dataset preparation, multiple baseline training scripts, a custom detail-recovery module, inference and evaluation helpers, Grad-CAM/attention visualization tools, and vendored reference implementations for comparison experiments.

> [!IMPORTANT]
> **Project status.** This is an experimental research codebase. The root pipelines target seven-class FER2013, and several models/scripts coexist rather than forming one unified framework. Datasets and trained weights are **not** included. Review [Known limitations](#known-limitations) before running or reusing the code.

---

## 📌 Project at a glance

| Aspect | Current implementation |
| --- | --- |
| Task | Seven-class facial expression recognition: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise |
| Dataset pipeline | FER2013 CSV → ImageFolder directories (`train` / `val` / `test`) |
| Frameworks | PyTorch, torchvision, timm, vit-pytorch |
| Root models | Swin baseline, Swin + TDR, custom CNN (`FER_CNN`), ViT, LANMSFF |
| Reference models | Vendored LANMSFF, PCNN, and ORSANet code under `external/` |
| Input sizes | 224×224 RGB for Swin/CNN/ViT/TDR; 64×64 grayscale for LANMSFF |
| Visualization | Grad-CAM heatmaps, attention maps, Swin-vs-TDR comparison, matrix rendering |
| Assets | No datasets, no checkpoints; the only weight pointer is `Models/link_download_model.txt` |

---

## 🗂️ Repository layout

```text
SthFER/
├── LICENSE
├── README.md
├── usage_guide.md
├── requirements.txt
├── run.sh
├── train_lanmsff.py
├── predict_image.py
├── predict_image_vit.py
├── generate_gradcam.py
├── generate_gradcam_cnn.py
├── generate_gradcam_lanmsff.py
├── generate_gradcam_pcnn.py
├── generate_gradcam_vit.py
├── generate_comparison.py
├── matrices_to_images.py
├── Models/
│   └── link_download_model.txt
├── utilities/
│   ├── preprocess_data.py
│   ├── train_model.py
│   ├── train_cnn.py
│   ├── train_vit.py
│   ├── train_tdr.py
│   ├── evaluate_model.py
│   ├── evaluate_vit.py
│   ├── tdr.py
│   ├── vit_model.py
│   └── heatmap_vit.py
└── external/
    ├── LANMSFF/
    ├── ORSANet-master/
    └── PCNN/
```

---

## 🧠 Models and modules

### Swin baseline

- **Training:** `utilities/train_model.py`
- **Backbone:** `timm.create_model('swin_base_patch4_window7_224', pretrained=True, num_classes=0)`
- **Classifier:** `Linear(num_features, 512) → ReLU → Dropout(0.6) → Linear(512, 7)`
- **Input:** 224×224 RGB with ImageNet normalization
- **Defaults:** 10 epochs, batch size 32, learning rate 1e-4, AdamW
- **Checkpoint:** raw state dict (`backbone.*`, `classifier.*`) saved to `Models/Swin_Transformer/best_model.pth`; selected by training accuracy because there is no validation loop.

> Downstream Swin scripts expect a raw **Swin-Small** state dict, not this Swin-Base training output. See [Known limitations](#known-limitations).

### Swin + TDR (Token Detail Recovery)

- **Implementation:** `utilities/tdr.py` (`TDRModule`, `SwinTDR`), trained by `utilities/train_tdr.py`, compared by `generate_comparison.py`.
- **Backbone:** `swin_small_patch4_window7_224` with `features_only=True, out_indices=(0, 1, 2, 3)`, producing four feature stages (96 / 192 / 384 / 768 channels at 56 / 28 / 14 / 7 spatial size).
- **Multi-scale alignment:** each stage is projected by a 3×3 convolution + BatchNorm + ReLU to 256 channels, then bilinearly resized to 7×7 and concatenated into 1024 channels.
- **Spatial gate:** `1×1 Conv → BN → ReLU → 1×1 Conv → Sigmoid` produces a single-channel gate for selecting informative spatial positions.
- **Fusion and detail enhancement:** the concatenated features pass through two 3×3 convolutions (1024 → 512 → 768), followed by a gated residual branch:
  `out = fused + gate × detail_enhance(fused)`.
  The detail branch uses a grouped 3×3 convolution (`groups=768/16=48`), a 1×1 convolution, BatchNorm, and ReLU.
- **Classifier:** AdaptiveAvgPool → Flatten → `Linear(768, 512) → ReLU → Dropout(0.5) → Linear(512, 7)`.
- **Training schedule:** first freezes the backbone and trains TDR + classifier for 15 epochs; from epoch 16 it unfreezes the full model and fine-tunes with a lower learning rate. Defaults: 30 epochs, batch 64, learning rate 1e-3, fine-tune learning rate 1e-5, AdamW + cosine annealing.
- **Bootstrap weights:** expects an external raw Swin-Small checkpoint. If the path is missing, the backbone is randomly initialized without failing.

### Custom CNN (`FER_CNN`)

- **Implementation:** `utilities/train_cnn.py`; Grad-CAM target `block4_conv2`.
- **Architecture:** four convolutional blocks, each with two 3×3 conv + BatchNorm + ReLU layers, MaxPool, and spatial dropout. Channel progression: 3 → 64 → 128 → 256 → 512; the final block uses 512 → 512 channels.
- **Classifier:** AdaptiveAvgPool(4, 4) → Flatten → Linear(8192, 256) → BatchNorm → ReLU → Dropout → Linear(256, 7).
- **Training:** 224×224 RGB with ImageNet normalization and augmentation (horizontal flip, rotation, color jitter); Adam with weight decay 1e-4 and ReduceLROnPlateau. Defaults: 50 epochs, batch 64, learning rate 1e-3, dropout 0.4.
- **Checkpoint:** dictionary with `model_state_dict`, `epoch`, `accuracy`, and `model_args`; saved to `Models/CNN/best_model.pth`.

### Vision Transformer (ViT)

- **Implementation:** `utilities/vit_model.py` (`CustomViT`, `CustomViTWithHead`), based on `vit-pytorch`.
- **Configuration:** image size 224, patch size 32, embedding dimension 1024, depth 6, 16 attention heads, MLP dimension 2048.
- **Custom head:** `ViT(num_classes=0)` backbone followed by `Linear(1024, 512) → ReLU → Dropout(0.6) → Linear(512, 7)`.
- **Training:** `utilities/train_vit.py` has no CLI arguments; it hardcodes 50 epochs, batch 32, learning rate 1e-4, AdamW, and cosine annealing, saving the best validation state dict to `Models/ViT_Model/best_model_vit.pth`.
- **Inference/evaluation:** `predict_image_vit.py`, `utilities/evaluate_vit.py`, `generate_gradcam_vit.py`, and `utilities/heatmap_vit.py`. Their output-shape assumptions are not uniform across `vit-pytorch` versions; see [Known limitations](#known-limitations).

### LANMSFF

- **Implementation:** `external/LANMSFF/model.py`, trained by `train_lanmsff.py`, visualized by `generate_gradcam_lanmsff.py`.
- **Architecture:** lightweight fully convolutional network with two-path convolutions, **MassAtt** (channel + spatial attention), and **PWFS** (Pixel-Wise Feature Selection, applied to the block 1–3 outputs). PWFS splits each feature map into three channel groups and averages the element-wise maximum and median.
- **Input:** 64×64 single-channel grayscale; training uses random horizontal flip and rotation.
- **Training defaults:** 100 epochs, batch 32, learning rate 1e-3, Adam, weight decay 0.0; ReduceLROnPlateau with patience 9 and early stopping with patience 14 on validation loss.
- **Checkpoint:** dictionary with `model_state_dict`, `model_args`, epoch/metric fields; saved to `Models/LANMSFF/best_model.pth` only when a valid non-empty validation split exists.

### Vendored reference models

- **PCNN** (`external/PCNN/`): multiple ResNet-18 branches for global and local facial regions, with spatial transformer correction and feature fusion. The root Grad-CAM helper imports its network definition; upstream training and validation scripts are not wired into root entry points.
- **ORSANet** (`external/ORSANet-master/`): semantic/landmark-guided network code and training/testing scripts kept as an upstream reference snapshot. No root-level integration or Grad-CAM wrapper is present.
- **LANMSFF** (`external/LANMSFF/`): model code used by the root training and Grad-CAM scripts; notebooks are kept as reference material.

Exact layer definitions are in the corresponding source files; the summaries above prioritize the interfaces needed to run and extend the code.

---

## 📊 Dataset and preprocessing

Only the FER2013 pipeline is implemented. The preprocessing script has no CLI arguments and uses hardcoded paths.

1. Download the FER2013 CSV from the [Kaggle challenge](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/overview).
2. Place it at `fer2013/fer2013.csv` with columns `emotion`, `pixels`, and `Usage`.
3. Run:

```bash
python utilities/preprocess_data.py
```

The script decodes each 48×48 pixel string and writes JPEG files under:

```text
FER2013_processed/
├── train/<Emotion>/
├── val/<Emotion>/
└── test/<Emotion>/
```

Split mapping: `Training → train`, `PublicTest → val`, all other `Usage` values → `test`.

<a id="label-order"></a>

### Label order

The preprocessing mapping is:

| CSV value | Folder name |
| ---: | --- |
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

Training and evaluation use `torchvision.datasets.ImageFolder`, which sorts folders alphabetically:

```text
0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Neutral, 5 Sad, 6 Surprise
```

Several inference and heatmap scripts instead hardcode `['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']`. For models trained through this pipeline, predicted indices 4–6 can be displayed under the wrong class names. See [Known limitations](#known-limitations).

---

## ⚙️ Setup

Run commands from the repository root. The project is not packaged and has no `setup.py`/`pyproject.toml`.

```bash
git clone https://github.com/Gungnir-01/SthFER.git
cd SthFER

python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows PowerShell
# .\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

# Needed by Grad-CAM / comparison scripts but absent from requirements.txt
pip install pytorch-grad-cam scipy
```

- `requirements.txt` specifies `torch>=2.0.0`, `torchvision>=0.15.0`, `timm==0.9.2`, and `vit-pytorch>=0.40.0`; no Python or CUDA version is pinned. Install the PyTorch build matching your hardware first.
- Optional dependencies for vendored reference scripts: `torchsampler` (ORSANet training), `thop` and `torchsummary` (PCNN validation).
- Most root scripts fall back to CPU; `utilities/evaluate_model.py` hardcodes CUDA, and external ORSANet/PCNN scripts assume CUDA.

---

## 🚀 Quick start

The repository ships **no datasets or weights**. The commands below use the coherent CNN training/Grad-CAM pair.

```bash
# 1. Preprocess FER2013 (expects fer2013/fer2013.csv)
python utilities/preprocess_data.py

# 2. Train the custom CNN
python utilities/train_cnn.py --epochs 50 --batch_size 64 --lr 1e-3 --save_dir Models/CNN

# 3. Generate a Grad-CAM overlay and a pure heatmap
python generate_gradcam_cnn.py path/to/face.jpg --model Models/CNN/best_model.pth
```

LANMSFF example:

```bash
python train_lanmsff.py --epochs 100 --batch_size 32 --lr 1e-3 --save_dir Models/LANMSFF
python generate_gradcam_lanmsff.py path/to/face.jpg --model Models/LANMSFF/best_model.pth
```

See [usage_guide.md](./usage_guide.md) for every training/inference entry point, CLI default, checkpoint format, visualization script, and external reference setup.

---

## 🔍 Visualization entry points

| Script | Purpose | Default output |
| --- | --- | --- |
| `generate_gradcam.py` | Swin Grad-CAM | `heatmaps/gradcam_<filename>` |
| `generate_gradcam_cnn.py` | CNN Grad-CAM + pure heatmap | `heatmaps/cnn_gradcam_<emotion>_<base>.png`, `heatmaps/cnn_heatmap_<emotion>_<base>.png` |
| `generate_gradcam_lanmsff.py` | LANMSFF Grad-CAM | `heatmaps_lanmsff/lanmsff_gradcam_<emotion>_<base>.png` |
| `generate_gradcam_pcnn.py` | PCNN Grad-CAM | `heatmaps_pcnn/pcnn_gradcam_<emotion>_<base>.png` |
| `generate_gradcam_vit.py` | ViT Grad-CAM | `heatmaps_vit/gradcam_vit_<filename>` |
| `generate_comparison.py` | Swin vs Swin+TDR attention comparison | `comparison/<base>_1_no_tdr.png`, `_2_with_tdr.png`, `_3_detail_diff.png` |
| `utilities/heatmap_vit.py` | ViT layer attention and prediction plots | `heatmap_results/<i>_heatmap.png` from `heatmap_inputs/1.png`–`21.png` |
| `matrices_to_images.py` | Render four precomputed attention matrices | `yikuyou/*_matrix_heatmap.png`, `*_matrix_colorbar.png`, `*_matrix_comparison.png` |

The matrix renderer expects `<prefix>_stage0_matrix.npy` through `<prefix>_stage3_matrix.npy` in `yikuyou/`; no generator for those `.npy` files is included.

---

<a id="known-limitations"></a>

## ⚠️ Known limitations

1. **No datasets or weights.** All data and checkpoints must be obtained separately. `Models/link_download_model.txt` contains a single external drive URL with no model metadata; it has not been verified as compatible with any script.
2. **Swin training/inference mismatch.** `utilities/train_model.py` trains a Swin-Base model with a custom classifier, whereas `predict_image.py`, `utilities/evaluate_model.py`, `generate_gradcam.py`, `generate_comparison.py`, and TDR expect a raw Swin-Small checkpoint at `Models/Swin_Transformer/best_model.pth`. Loading with `strict=False` can silently leave weights uninitialized.
3. **ViT API/version issues.** `predict_image_vit.py` contains a stray closing quote and does not parse. Under `vit-pytorch` 1.21.5, `CustomViTWithHead` returns per-token logits (`[B, 50, 7]`), while several scripts assume different shapes; `utilities/heatmap_vit.py` also post-processes token logits in a way that can mis-index class names or raise an `IndexError`. Pin and verify a compatible `vit-pytorch` version before use.
4. **Label mapping.** `ImageFolder` uses alphabetical class order, while several inference/heatmap scripts hardcode a different order. See [Label order](#label-order).
5. **Grad-CAM preprocessing differs.** `generate_gradcam.py` and `generate_gradcam_vit.py` resize and divide by 255 but omit ImageNet normalization, unlike training and prediction scripts.
6. **Ignored or unsafe options.** `generate_gradcam_cnn.py --no-smooth` is parsed but unused; `generate_gradcam_pcnn.py --model` is ignored; `generate_comparison.py` warns and continues with a randomly initialized TDR when its checkpoint is missing; `train_tdr.py` silently randomizes the backbone when `--swin_weights` is absent.
7. **External code is not turnkey.** PCNN/ORSANet weights and some dependencies are absent. ORSANet has no root-level entry point. Only LANMSFF includes a separate LICENSE in `external/`; the PCNN and ORSANet snapshots contain no license text.
8. **Hardcoded environment assumptions.** `run.sh` assumes the repository is at `/root/autodl-tmp/SthFER` with a `venv`; `utilities/evaluate_model.py` hardcodes CUDA; `utilities/heatmap_vit.py` reads fixed filenames `1.png`–`21.png` from `heatmap_inputs/`.
9. **Missing declared dependencies.** `pytorch-grad-cam` and `scipy` are imported by visualization scripts but absent from `requirements.txt`.

---

## 📄 License

The repository-level [LICENSE](./LICENSE) is the MIT License. Only `external/LANMSFF/` includes its own [LICENSE](./external/LANMSFF/LICENSE); the PCNN and ORSANet snapshots under `external/` include README files but no license text. Verify upstream terms before reusing those components.
