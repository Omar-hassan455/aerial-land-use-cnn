# 🛰️ Aerial Land-Use Recognition with CNNs

Five-class aerial image classification on **UC Merced Land Use** (agricultural, airplane, baseball diamond, beach, buildings). The project compares a small CNN trained from scratch, a dilated-convolution ablation, and **MobileNetV2 transfer learning**, then tests how each model holds up under blur and grayscale and explains its decisions with **Grad-CAM**.

Deep Learning final project, Team **DL2-03**, Arab Academy for Science, Technology & Maritime Transport (College of AI, Alamein), Fall 2026–27. Supervised by Eng. Ahmed Metwalli.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)

## Results

100 clean test images (20 per class), best validation-loss checkpoint of each model:

| Model | Trainable params | Accuracy | Macro-F1 | Blur acc | Grayscale acc | CPU latency |
|---|---|---|---|---|---|---|
| A: custom CNN (scratch) | 25,829 | 0.64 | 0.632 | 0.50 | 0.42 | ≈4 ms |
| A-D: same CNN, dilated conv2 | 25,829 | 0.63 | 0.627 | 0.48 | 0.44 | ≈4 ms |
| B0: MobileNetV2, frozen backbone | 41,157 | **0.99** | **0.990** | 0.99 | 0.97 | ≈37 ms |
| B1: MobileNetV2, last 20 layers fine-tuned | 1,236,037 | **0.99** | **0.990** | 0.99 | 0.96 | ≈37 ms |

**Takeaways**

- Pretrained ImageNet features dominate: B0 and B1 reach 99% while the scratch CNNs stay around 64%.
- Dilation grows the receptive field (22 → 26 px) at the same parameter count but gives no measurable gain.
- The scratch models rely on colour and global texture, so they lose 14–22 points under blur and grayscale. The pretrained models barely change.
- Grad-CAM shows the pretrained model attends to local, class-defining objects, while the scratch CNN looks at colour and texture. **B0 is the recommended model**: same accuracy as B1, simpler and more robust.

<p align="center">
  <img src="figures/confusion_matrices.png" width="90%" />
</p>
<p align="center">
  <img src="figures/gradcam.png" width="90%" />
</p>

## Method

- **Data:** TFDS `uc_merced`, labels 0–4, 100 images per class split 60/20/20 with seed 2035 (300 / 100 / 100). `split_manifest.csv` stores the index, label, split and MD5 hash of every image so the split can be rebuilt exactly. Duplicates and near-duplicates were checked with MD5 and perceptual hashes.
- **Preprocessing:** resize to 96×96, horizontal flip and ±10° rotation for training only. Scaling lives inside each model so every model gets identical input arrays.
- **Models:** three Conv–Pool blocks (16/32/64 filters) → GAP → Dense for A and A-D. MobileNetV2 with a new head for B0, then fine-tuned from the best B0 checkpoint at lr 1e-5 with BatchNorm frozen for B1.
- **Evaluation:** accuracy, macro-F1, confusion matrices, learning curves, blur (σ = 0.8) and grayscale robustness, CPU latency, Grad-CAM and error analysis.

## Team

| Member | Role |
|---|---|
| Abdulrahman Mohamed Fathy Khalil | Role A: data pipeline and custom CNN |
| Ali Hossam Helmy El-Ayouty | Role B: transfer learning and fine-tuning |
| **Omar Hassan Abu Saada** | **Role C: evaluation and analysis** (results table, confusion matrices, robustness, latency, Grad-CAM, error analysis, report) |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook DL2-03_UCMerced_Project.ipynb   # Run All, about 1 minute on a laptop CPU
```

The notebook downloads UC Merced through TensorFlow Datasets (a mirror is used if the official server is down, accepted only when its SHA-256 matches the TFDS checksum). It runs on Google Colab too. Trained weights are not included in this repo; running the notebook recreates them.

## Files

| File | Content |
|---|---|
| `DL2-03_UCMerced_Project.ipynb` | Full project with outputs |
| `Technical_Report_DL2-03.pdf` | 8-page technical report |
| `results.csv` | Evidence table for all four models |
| `split_manifest.csv` | Exact train/validation/test split |
| `figures/` | Samples, duplicate check, learning curves, confusion matrices, robustness views, Grad-CAM |
| `requirements.txt` | Package versions used |

## References

- Yang & Newsam (2010), *Bag-of-visual-words and spatial extensions for land-use classification* (UC Merced dataset)
- Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*
- Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks*
