# Kidney Disease Detection

[![tests](https://github.com/Vivekbhamboo7/kidney-disease-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Vivekbhamboo7/kidney-disease-detection/actions/workflows/tests.yml)

A CNN that classifies kidney CT-style images into four classes —
**Normal, Cyst, Stone, Tumor** — implemented from scratch in NumPy.

> ⚠️ **Honest rebuild note.** This was originally a college project
> (Python, TensorFlow, CNN, OpenCV, with VGG16/ResNet transfer-learning
> experiments on CT scan images). The original code and data were not
> retained. This repository is a **fresh rebuild from December 2026**
> that recreates the same pipeline — image preprocessing, a
> convolutional neural network, training and evaluation — using
> **synthetic CT-like images** and a **from-scratch NumPy CNN**, so it
> runs anywhere with no downloads.
>
> **There is no real patient data in this project. This is not a
> medical device and must not be used for diagnosis.** The synthetic
> patterns are simple geometric stand-ins (dark round cyst, bright
> calcified stone, irregular tumour mass), not medically realistic
> scans, so the accuracy numbers below say nothing about performance
> on real CT images.

## Sample synthetic images

| Normal | Cyst | Stone | Tumor |
|---|---|---|---|
| ![Normal](samples/normal.png) | ![Cyst](samples/cyst.png) | ![Stone](samples/stone.png) | ![Tumor](samples/tumor.png) |

## How it works

```
synthetic generator ──► preprocessing ──► CNN (NumPy, from scratch)
 64x64 grayscale        resize 32x32       Conv(8) → ReLU → MaxPool
 4 classes, seeded      normalise          Conv(16) → ReLU → MaxPool
                        flip augmentation  Dense(64) → ReLU → Dense(4)
                                           softmax + cross-entropy, Adam
```

- `kidney_detection/data.py` — deterministic synthetic image
  generator and stratified train/test split.
- `kidney_detection/preprocess.py` — bilinear resize, normalisation,
  flip augmentation.
- `kidney_detection/cnn.py` — Conv2D (im2col), ReLU, MaxPool2D,
  Dense, softmax cross-entropy, Adam, save/load. Gradient-checked
  in the tests.
- `kidney_detection/metrics.py` — accuracy, confusion matrix,
  per-class precision/recall/F1.
- `kidney_detection/cli.py` — `generate` / `train` / `evaluate` /
  `predict` commands.

### Original stack → this rebuild

| Original college project | This rebuild |
|---|---|
| TensorFlow/Keras CNN | CNN written from scratch in NumPy (`cnn.py`) |
| VGG16 / ResNet transfer learning | Not included — roadmap item, needs real data |
| OpenCV preprocessing | NumPy equivalents (`preprocess.py`) |
| Real CT scan dataset | Synthetic generator, no patient data (`data.py`) |
| Keras `fit` / `evaluate` | Hand-written training loop + metrics module |

## Results (actual run, synthetic data)

Trained on 800 synthetic images, tested on 200 held-out synthetic
images, 12 epochs, ~20 seconds on CPU:

- **Train accuracy: 0.958**
- **Test accuracy: 0.935 (187/200)**

Confusion matrix (rows = true, columns = predicted):

```
             Normal    Cyst   Stone   Tumor
     Normal      49       0       0       1
       Cyst       1      47       2       0
      Stone       0       0      42       8
      Tumor       1       0       0       49
```

| class  | precision | recall | F1    | support |
|--------|-----------|--------|-------|---------|
| Normal | 0.961     | 0.980  | 0.970 | 50      |
| Cyst   | 1.000     | 0.940  | 0.969 | 50      |
| Stone  | 0.955     | 0.840  | 0.894 | 50      |
| Tumor  | 0.845     | 0.980  | 0.907 | 50      |

The main confusion is Stone → Tumor: a large bright stone can look
like a small bright tumour mass at 32×32 resolution. Again — these
numbers measure how learnable the synthetic patterns are, nothing
medical.

## Run it

Requires Python 3.10+ and NumPy. Pillow is optional (only for
`predict --image`).

```bash
pip install numpy

python -m kidney_detection generate            # 1000 synthetic images
python -m kidney_detection train --epochs 12   # trains, saves model.npz
python -m kidney_detection evaluate            # confusion matrix + scores
python -m kidney_detection evaluate --confusion-csv counts.csv  # actual rows, predicted columns
python -m kidney_detection predict --sample-class Stone
python -m kidney_detection predict --image samples/tumor.png
```

Run the tests (21 tests: CSV export, generator, preprocessing, layer shapes,
convolution gradient check, training loss, metrics):

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- [ ] Train on a real, properly licensed kidney CT dataset
- [ ] TensorFlow/Keras version with VGG16/ResNet transfer learning
      (the original college approach)
- [ ] Grad-CAM style heatmaps to see what the CNN attends to
- [ ] Larger input resolution and a deeper network

## Licence

MIT — see [LICENSE](LICENSE).
