# Lung and Colon Cancer Histopathology (LC25000)

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-lung-colon-histopathology/blob/main/notebooks/train_colab.ipynb)

**Modality:** Histopathology
**Dataset:** [andrewmvd/lung-and-colon-cancer-histopathological-images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
**Task:** classification

5-class tissue classification (lung/colon adenocarcinoma, benign, squamous).

## What this project tries to beat
Accuracy saturates near 100 percent here, so contribute a robustness analysis with stain augmentation instead of chasing decimals.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=1.0000, accuracy=0.9994, macro_f1=0.9994, balanced_accuracy=0.9994 |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=1.0000, accuracy=0.9994, macro_f1=0.9994, balanced_accuracy=0.9994 |

![confusion.png](results/07_lung_colon_histopathology/confusion.png)
![roc.png](results/07_lung_colon_histopathology/roc.png)
![curves.png](results/07_lung_colon_histopathology/curves.png)
![gradcam.png](results/07_lung_colon_histopathology/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 1,800 images. Both models score 99.94%, so this benchmark is saturated. LC25000 was created by augmenting about 1,250 original photographs to 25,000 images and the split here is by image, so near-duplicates of training images can appear in the test set. These numbers say little about real clinical performance.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Stain-colour augmentation robustness test
- Augmented-copy leakage discussion
- Feature embeddings with UMAP

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
