# Usage Guide — Legacy FER2013 Experimental Workspace

This guide documents the **existing code** in this repository. It is a reference for the legacy FER2013 baseline experiments and visualization tools only.

> [!IMPORTANT]
> **Scope.** This guide documents the legacy root scripts, which target seven-class FER2013 and are experimental. They are standalone baselines and utilities rather than one unified framework, and datasets or weights are not included. Review [Known limitations](#known-limitations) before relying on them.

---

## 📦 Environment

Run commands from the repository root. The project is not packaged and has no `setup.py`/`pyproject.toml`; most scripts assume this working directory, while a few contain hardcoded absolute paths (see [Known limitations](#known-limitations)).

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

# Used by Grad-CAM and comparison scripts, but missing from requirements.txt
pip install pytorch-grad-cam scipy
```

- `requirements.txt` requires `torch>=2.0.0`, `torchvision>=0.15.0`, `timm==0.9.2`, and `vit-pytorch>=0.40.0`; no Python or CUDA version is pinned. Install the PyTorch build appropriate for your hardware first.
- Optional dependencies for vendored reference code: `torchsampler` (ORSANet training), `thop` and `torchsummary` (PCNN validation scripts).
- Most root scripts fall back to CPU when CUDA is unavailable. `utilities/evaluate_model.py` hardcodes CUDA, and the external ORSANet/PCNN scripts assume CUDA.
- The repository ships **no datasets and no model weights**.

---

## 🗃️ FER2013 data preparation

The only supported dataset pipeline is FER2013. The preprocessing script has no CLI arguments and uses hardcoded paths.

1. Download the FER2013 CSV from the [Kaggle challenge](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/overview) and place it at `fer2013/fer2013.csv`.
2. Confirm the CSV has the expected columns: `emotion`, `pixels`, and `Usage`.
3. Run:

```bash
python utilities/preprocess_data.py
```

The script decodes each 48×48 pixel string and writes JPEG images to:

```text
FER2013_processed/
├── train/<Emotion>/
├── val/<Emotion>/
└── test/<Emotion>/
```

Split mapping: `Training → train`, `PublicTest → val`, all other `Usage` values → `test`. The preprocessing label mapping is:

| CSV value | Folder name |
| ---: | --- |
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

<a id="class-index-caveat"></a>

### ⚠️ Class-index caveat

Training and evaluation load data with `torchvision.datasets.ImageFolder`, which sorts folder names alphabetically:

```text
0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Neutral, 5 Sad, 6 Surprise
```

Several inference and heatmap scripts instead hardcode `['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']`. For models trained on this pipeline, predicted indices 4–6 can be displayed under the wrong names. Treat those labels as unreliable until the scripts use `ImageFolder.classes` or an explicit shared label map.

---

## 🧠 Training entry points

All commands below assume `FER2013_processed/` already exists. Defaults are taken from the current argparse definitions or hardcoded values.

| Model | Command (repository root) | Defaults | Saved checkpoint |
| --- | --- | --- | --- |
| Custom CNN (`FER_CNN`) | `python utilities/train_cnn.py` | 50 epochs, batch 64, lr 1e-3, dropout 0.4, Adam, `--data_dir FER2013_processed`, `--save_dir Models/CNN` | `Models/CNN/best_model.pth` (checkpoint dict) |
| LANMSFF | `python train_lanmsff.py` | 100 epochs, batch 32, lr 1e-3, Adam, early stopping patience 14, `--data_dir FER2013_processed`, `--save_dir Models/LANMSFF` | `Models/LANMSFF/best_model.pth` (checkpoint dict) |
| Swin baseline | `python utilities/train_model.py` | 10 epochs, batch 32, lr 1e-4, AdamW, `--data_dir FER2013_processed`, `--save_dir Models/Swin_Transformer` | `Models/Swin_Transformer/best_model.pth` (raw state dict) |
| Swin + TDR | `python utilities/train_tdr.py` | 30 epochs, batch 64, lr 1e-3, unfreeze epoch 15, fine-tune lr 1e-5, `--data_dir FER2013_processed` | `Models/Swin_Transformer/best_model_tdr.pth` (raw state dict) |
| ViT | `python utilities/train_vit.py` | No CLI arguments; hardcoded 50 epochs, batch 32, lr 1e-4, AdamW + cosine annealing | `Models/ViT_Model/best_model_vit.pth` (raw state dict) |

### Custom CNN

```bash
python utilities/train_cnn.py \
  --epochs 50 --batch_size 64 --lr 1e-3 \
  --data_dir FER2013_processed --save_dir Models/CNN --dropout 0.4
```

The CNN uses 224×224 RGB inputs with ImageNet normalization. It saves a dictionary containing `model_state_dict`, `epoch`, `accuracy`, and `model_args`. If no `val` split exists, the best model is selected by training accuracy.

### LANMSFF

```bash
python train_lanmsff.py \
  --epochs 100 --batch_size 32 --lr 1e-3 \
  --data_dir FER2013_processed --save_dir Models/LANMSFF \
  --num_classes 7 --patience 14 --lr_patience 9 --weight_decay 0.0
```

LANMSFF uses 64×64 grayscale inputs. It saves `best_model.pth` **only if `FER2013_processed/val` exists and is a valid, non-empty ImageFolder split**, selecting by validation loss. After training it reloads the best checkpoint and evaluates on `test` when present. The checkpoint is a dictionary with `model_state_dict`, `model_args`, and training metrics.

### Swin baseline — checkpoint warning

```bash
python utilities/train_model.py \
  --epochs 10 --batch_size 32 --lr 1e-4 \
  --data_dir FER2013_processed --save_dir Models/Swin_Transformer
```

This trains `timm.create_model('swin_base_patch4_window7_224', pretrained=True, num_classes=0)` with a custom classifier head (`Linear → ReLU → Dropout → Linear`). There is no `--model` argument and no validation/test loop; the checkpoint is selected by training accuracy and stores keys under `backbone.*` and `classifier.*`.

**This checkpoint is not compatible with the downstream Swin scripts**, which construct a raw `swin_small_patch4_window7_224` model and load with `strict=False`. See [Checkpoints and compatibility](#checkpoints-and-compatibility).

### Swin + TDR

```bash
python utilities/train_tdr.py \
  --epochs 30 --batch_size 64 --lr 1e-3 --lr_finetune 1e-5 \
  --unfreeze_epoch 15 --num_workers 4 \
  --data_dir FER2013_processed \
  --swin_weights path/to/swin_small_patch4_window7_224.pth \
  --save_path Models/Swin_Transformer/best_model_tdr.pth
```

> The `--swin_weights` argument must point to an **external raw Swin-Small checkpoint**. Do not pass the output of `utilities/train_model.py`; that script produces a Swin-Base model with a custom classifier head.

TDR (Token Detail Recovery) fuses four Swin stages through a gated residual module. Training freezes the backbone and trains TDR plus the classifier for the first 15 epochs, then unfreezes the full model at epoch 16 with a lower learning rate.

The backbone bootstrap must be a raw Swin-Small checkpoint. If `--swin_weights` is missing, the script does **not** fail: the backbone is randomly initialized. The output is a raw state dict with `backbone.*`, `tdr.*`, and `classifier.*` keys.

### ViT

```bash
python utilities/train_vit.py
```

This script has no argparse interface. Hyperparameters, data paths, and output paths are hardcoded. It reads `FER2013_processed/train` and `FER2013_processed/val`, uses `CustomViTWithHead` (224×224 RGB, patch 32, dim 1024, depth 6, heads 16), and saves the best validation checkpoint to `Models/ViT_Model/best_model_vit.pth`.

ViT inference and evaluation scripts are not consistent with the output shape returned by newer `vit-pytorch` versions; see the limitations below.

---

## 🔍 Inference, evaluation, and visualization

> No checkpoints are included. Every script below requires weights that you must supply or train.

| Script | Invocation | Expected checkpoint / input | Output / notes |
| --- | --- | --- | --- |
| Swin prediction | `python predict_image.py path/to/face.jpg` | Raw Swin-Small state dict at `Models/Swin_Transformer/best_model.pth` | Prints the predicted emotion, confidence, and seven class probabilities. No CLI flags. |
| Swin evaluation | `python utilities/evaluate_model.py` | Same raw Swin-Small state dict; test data at `FER2013_processed/test` | Prints a classification report. Hardcodes CUDA. No CLI flags. |
| Swin Grad-CAM | `python generate_gradcam.py path/to/face.jpg` | Same raw Swin-Small state dict | Writes `heatmaps/gradcam_<filename>`. No CLI flags. Input is not ImageNet-normalized. |
| CNN Grad-CAM | `python generate_gradcam_cnn.py path/to/face.jpg --model Models/CNN/best_model.pth --output-dir heatmaps` | CNN checkpoint dict from `train_cnn.py` | Writes `heatmaps/cnn_gradcam_<emotion>_<base>.png` and a pure heatmap. `--no-smooth` is parsed but has no effect. |
| LANMSFF Grad-CAM | `python generate_gradcam_lanmsff.py path/to/face.jpg --model Models/LANMSFF/best_model.pth --output-dir heatmaps_lanmsff` | LANMSFF checkpoint dict from `train_lanmsff.py` | Writes `heatmaps_lanmsff/lanmsff_gradcam_<emotion>_<base>.png`. |
| Swin/TDR comparison | `python generate_comparison.py path/to/face.jpg --swin-model Models/Swin_Transformer/best_model.pth --tdr-model Models/Swin_Transformer/best_model_tdr.pth` | Raw Swin-Small checkpoint and Swin+TDR checkpoint | Writes three images under `comparison/`: without TDR, with TDR, and a detail-difference map. If the TDR checkpoint is missing, the script warns and continues with a randomly initialized TDR. |
| PCNN Grad-CAM | `python generate_gradcam_pcnn.py path/to/face.jpg --output-dir heatmaps_pcnn` | `external/PCNN/experiment/fer2013/fer2013.pth` and `external/PCNN/models/resnet18_msceleb.pth` | Both checkpoints are absent; `--model` is currently ignored. See [external/PCNN/README.md](./external/PCNN/README.md). |
| ViT prediction | `python predict_image_vit.py path/to/face.jpg` | `Models/ViT_Model/best_model_vit.pth` | **Currently not runnable as written:** the file ends with a stray `"` (line 56), causing a syntax error. |
| ViT evaluation | `python utilities/evaluate_vit.py` | `Models/ViT_Model/best_model_vit.pth`; `FER2013_processed/test` | Prints a classification report and confusion matrix, but assumes a ViT output contract that newer `vit-pytorch` releases do not satisfy. |
| ViT Grad-CAM | `python generate_gradcam_vit.py path/to/face.jpg` | `Models/ViT_Model/best_model_vit.pth` | Writes `heatmaps_vit/gradcam_vit_<filename>`. Input is not ImageNet-normalized; output-shape assumptions depend on `vit-pytorch`. |
| ViT attention heatmaps | `python utilities/heatmap_vit.py` | Fixed filenames `heatmap_inputs/1.png`–`21.png` relative to the repository root | Not CLI-configurable; its prediction post-processing also assumes a different ViT output shape than `vit-pytorch 1.21.5` provides. |
| Attention matrices to PNG | `python matrices_to_images.py` | `yikuyou/<prefix>_stage{0..3}_matrix.npy` | Converts four precomputed matrices into heatmaps and a 2×2 comparison in `yikuyou/`. No generator for the `.npy` inputs is included. |

### Grad-CAM environment check

The Grad-CAM scripts import `pytorch_grad_cam` and `scipy.ndimage`. Both must be installed separately because they are absent from `requirements.txt`:

```bash
pip install pytorch-grad-cam scipy
```

---

<a id="checkpoints-and-compatibility"></a>

## 💾 Checkpoints and compatibility

None of these files are tracked in the repository. `.gitignore` excludes `*.pth`/`*.pt` and most of `Models/`.

| Expected path | Producer | Consumers | Compatibility notes |
| --- | --- | --- | --- |
| `Models/Swin_Transformer/best_model.pth` | External raw Swin-Small checkpoint (no in-repo producer) | `predict_image.py`, `utilities/evaluate_model.py`, `generate_gradcam.py`, `generate_comparison.py`, `utilities/train_tdr.py` | Must be a raw timm `swin_small_patch4_window7_224` state dict. **Not** the output of `utilities/train_model.py`, which is Swin-Base plus a custom classifier. |
| `Models/Swin_Transformer/best_model_tdr.pth` | `utilities/train_tdr.py` | `generate_comparison.py` | Raw state dict with `backbone.*`, `tdr.*`, `classifier.*`. |
| `Models/CNN/best_model.pth` | `utilities/train_cnn.py` | `generate_gradcam_cnn.py` | Checkpoint dict with `model_args`; compatible with the CNN training script. |
| `Models/LANMSFF/best_model.pth` | `train_lanmsff.py` | `generate_gradcam_lanmsff.py` | Checkpoint dict; requires the `val` split during training. |
| `Models/ViT_Model/best_model_vit.pth` | `utilities/train_vit.py` | ViT scripts | Raw state dict. ViT inference/evaluation have output-contract issues. |
| `external/PCNN/experiment/fer2013/fer2013.pth` and `external/PCNN/models/resnet18_msceleb.pth` | Not included | `generate_gradcam_pcnn.py` | Download separately; see `external/PCNN/README.md`. External PCNN training/validation scripts use their own dataset-specific paths. |
| ORSANet checkpoints and pretrained backbones | Not included | `external/ORSANet-master/train.py`, `test.py` | See `external/ORSANet-master/README.md`; no root-level ORSANet entry point exists. |

`Models/link_download_model.txt` is the only weight-related file in the repository. It contains a single Google Drive URL without model metadata. It does not identify the model and has not been verified as compatible with any script.

---

## 🧩 Vendored reference code

| Directory | What it contains | Integration status |
| --- | --- | --- |
| `external/LANMSFF/` | PyTorch LANMSFF model, notebooks, upstream README and MIT license | Used by `train_lanmsff.py` and `generate_gradcam_lanmsff.py`. |
| `external/PCNN/` | Upstream PCNN training/validation scripts and network definition | Root integration imports its network definition in `generate_gradcam_pcnn.py`; the upstream train/val scripts are not wired into root entry points. Weights and extra dependencies are not bundled. Upstream training assumes its own dataset layout and CUDA (see its README). |
| `external/ORSANet-master/` | Upstream ORSANet models, training/testing code, README, and one figure | No root-level integration or Grad-CAM wrapper. Requires additional dependencies and pretrained weights. |

Each `external/` subdirectory includes its own README. Only `external/LANMSFF/` includes a LICENSE file (MIT, copyright 2024 aliezati1129); the PCNN and ORSANet snapshots contain no license text. Verify the upstream terms of those two projects before reuse, and do not assume the repository-level MIT license covers them.

---

## 🐚 `run.sh` (Linux/AutoDL only)

`run.sh` is a convenience wrapper for a specific Linux/AutoDL machine. It hardcodes:

```bash
PROJECT_DIR="/root/autodl-tmp/SthFER"
source venv/bin/activate
```

On another machine it will fail before running anything. It only covers preprocessing, Swin/CNN training, Swin/CNN Grad-CAM, Swin prediction/evaluation, and an environment check; it does not cover ViT, TDR, LANMSFF training, PCNN, or ORSANet. The in-repo checkpoint paths it checks are all absent until you supply weights.

Prefer the explicit Python commands in this guide and in [README.md](./README.md).

---

<a id="known-limitations"></a>

## ⚠️ Known limitations

1. **Standalone experiments.** The models are independent baselines and experimental branches rather than one unified pipeline; check each entry point’s weight and data assumptions before combining them.
2. **Swin checkpoint mismatch.** `utilities/train_model.py` (Swin-Base + custom head) is incompatible with the Swin-Small raw-weight consumers. `strict=False` can silently produce mostly uninitialized models.
3. **ViT output contract.** With `vit-pytorch 1.21.5`, `CustomViTWithHead` returns `[B, 50, 7]`; training and Grad-CAM slice token 0, whereas `predict_image_vit.py` and `evaluate_vit.py` assume a different shape. `utilities/heatmap_vit.py` also post-processes the token logits incorrectly, which can mis-index class names or raise an `IndexError`. `predict_image_vit.py` additionally fails to parse because of a trailing quote. Pin and verify a compatible version before use.
4. **Label mapping.** Several inference/heatmap scripts hardcode a class order that differs from `ImageFolder`’s alphabetical order. See [Class-index caveat](#class-index-caveat).
5. **Grad-CAM pre-processing mismatch.** `generate_gradcam.py` and `generate_gradcam_vit.py` resize and divide by 255 but omit ImageNet normalization, unlike their training/prediction counterparts.
6. **Ignored options.** `generate_gradcam_cnn.py --no-smooth` is unused; `generate_gradcam_pcnn.py --model` is ignored.
7. **Random fallbacks.** `train_tdr.py` silently starts with a random backbone when `--swin_weights` is absent. `generate_comparison.py` uses a randomly initialized TDR when the TDR checkpoint is absent.
8. **Hardcoded environment assumptions and assets.** `utilities/heatmap_vit.py` reads fixed `1.png`–`21.png` filenames from `heatmap_inputs/`; `matrices_to_images.py` requires precomputed `yikuyou/*.npy` from a generator not present in the repository; `utilities/evaluate_model.py` hardcodes CUDA; `run.sh` hardcodes its project path.
9. **Missing dependencies.** `pytorch-grad-cam` and `scipy` are required by visualization scripts but omitted from `requirements.txt`.
10. **No datasets or weights.** All data and checkpoints must be obtained separately. Verify any external download before use.

---

## 📄 License and support

The repository-level [LICENSE](./LICENSE) is MIT. Only LANMSFF among the vendored components includes a license file; the PCNN and ORSANet snapshots contain no license text, so verify their upstream terms before reuse. For project usage, see [README.md](./README.md).
