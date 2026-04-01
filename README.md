# 🧠 Analyzing the Age Delta: Identifying Variance in Facial Recognition

> ACM Research Project · University of Texas at Arlington · 2026  
> **Authors:** Mustafa Nazeer & Muhammad Mithani

---

## 📌 Overview

This project investigates how accurately a CNN can estimate a person's age from their face — and whether that accuracy varies by **race, gender, and facial region**. The gap between the model's prediction and the true age is what we call the **Age Delta**.

We built a Convolutional Neural Network **from scratch** (no pretrained weights) trained on 66,976 labeled face images, then analyzed its performance across demographic groups and occluded facial regions.

---

## 🏆 Results

| Metric | Value |
|--------|-------|
| Overall Validation Accuracy | **89.1%** |
| Total Images | **66,976** |
| Age Buckets | **5 classes** |
| Training Epochs | **20** |
| Hardware | **T4 GPU (Google Colab)** |

### Accuracy by Age Bucket
| Age Group | Accuracy |
|-----------|----------|
| Child (0–12) | 98.2% |
| Young Adult (19–35) | 89.7% |
| Adult (36–55) | 86.2% |
| Senior (56+) | 83.8% |
| Teen (13–18) | 79.0% |

### Accuracy by Race
| Race | Accuracy |
|------|----------|
| Asian | 94.9% |
| Other | 91.1% |
| White | 89.1% |
| Indian | 88.9% |
| Black | 82.5% |

### Accuracy by Gender
| Gender | Accuracy |
|--------|----------|
| Female | 91.1% |
| Male | 87.2% |

### Occlusion Experiment (Feature Importance)
| Region Blocked | Accuracy | Drop |
|----------------|----------|------|
| Baseline | 89.1% | — |
| Eyes | 65.8% | ▼ 23.3% |
| Nose | 67.9% | ▼ 21.3% |
| Forehead | 75.2% | ▼ 13.9% |
| Mouth | 77.9% | ▼ 11.3% |

> ✅ **Eyes are the most critical feature** for age estimation — blocking them causes the largest accuracy drop.

---

## 📁 Project Structure

```
age-delta/
├── age_estimation_project.ipynb   # Main Colab notebook (all 6 phases)
├── README.md                      # This file
└── age_delta_poster.png           # Research poster
```

---

## 🔬 Methodology

### Dataset
- **UTKFace** — 66,976 face images
- Labels encoded in filename: `age_gender_race_timestamp.jpg`
- Age (0–116), Gender (Male/Female), Race (White/Black/Asian/Indian/Other)

### Age Buckets
| Bucket | Range |
|--------|-------|
| Child | 0–12 |
| Teen | 13–18 |
| Young Adult | 19–35 |
| Adult | 36–55 |
| Senior | 56+ |

### Model Architecture
```
Input (128×128×3)
  → Conv Block 1: Conv2D(32) → BatchNorm → ReLU → MaxPool  [64×64]
  → Conv Block 2: Conv2D(64) → BatchNorm → ReLU → MaxPool  [32×32]
  → Conv Block 3: Conv2D(128) → BatchNorm → ReLU → MaxPool [16×16]
  → Conv Block 4: Conv2D(256) → BatchNorm → ReLU → MaxPool [8×8]
  → Global Average Pool
  → FC(256→128) → ReLU → Dropout(0.4)
  → FC(128→5)  ← 5 age bucket outputs
```

### Training Setup
- **Loss:** CrossEntropyLoss
- **Optimizer:** Adam (lr=1e-3, weight_decay=1e-4)
- **Scheduler:** StepLR (step=5, gamma=0.5)
- **Augmentation:** RandomHorizontalFlip, ColorJitter (lighting simulation)
- **Train/Val Split:** 80/20 stratified

---

## 💡 Hypotheses & Findings

| # | Hypothesis | Result |
|---|-----------|--------|
| H1 | Lighting & image quality affect accuracy | ✅ Confirmed — ColorJitter augmentation improved robustness |
| H2 | Some facial features matter more than others | ✅ Confirmed — Eyes cause 23.3% accuracy drop when occluded |
| H3 | Clothing/context could aid estimation | 🔄 Future work — requires multimodal model |

---

## 🚀 How to Run

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `age_estimation_project.ipynb`
3. Set runtime to **T4 GPU** (Runtime → Change runtime type)
4. Get a [Kaggle API token](https://www.kaggle.com/settings) and paste it in the token cell
5. Run all cells — training takes ~30–45 minutes

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-yellow)
![Dataset](https://img.shields.io/badge/Dataset-UTKFace-green)

- **PyTorch** — model building & training
- **torchvision** — image transforms
- **scikit-learn** — train/val split, metrics
- **matplotlib / seaborn** — visualizations
- **Pillow** — image loading

---

## 📊 Recommendations for Future Models

1. **Feature Attention** — Use Vision Transformers or attention mechanisms to weight eye-region features more heavily
2. **Balanced Training Data** — Oversample underrepresented groups (teens, Black faces) to close the 12.4% racial accuracy gap
3. **Multimodal Context** — Incorporate clothing/scene context to aid estimation in ambiguous teen/young adult cases
4. **Lighting Augmentation** — More aggressive brightness and shadow simulation beyond ColorJitter

---

## 📄 License

This project is for academic research purposes at UTA.
