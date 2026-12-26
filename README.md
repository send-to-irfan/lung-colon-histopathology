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

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. The split is **stratified by label** and made at image level (these datasets have no patient ids, so slices or images from one patient can fall on both sides). Training uses one split of the remaining 85%: about 70% of all images for training and 15% for validation (used for early stopping and model selection). In the published run this gave 10200 training/validation images and 1800 test images. Training was capped at 12000 images (a random subset) to fit the time budget.

- **Methodology.** `convnext_small.fb_in22k_ft_in1k` (timm, pretrained), input 256 px. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, vflip, color_jitter, brightness_contrast, rotation up to 180 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | convnext_small.fb_in22k_ft_in1k | resnet50.a1_in1k |
| image size | 256 | 256 |
| max epochs (early-stop patience) | 8 (8) | 10 (8) |
| batch size | 32 | 32 |
| learning rate / weight decay | 0.0002 / 0.05 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | cross-entropy, label smoothing 0.1, class-weighted | cross-entropy |
| folds | 1 | 1 |
| mixup / EMA / TTA | 0 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Accuracy, balanced accuracy, macro-F1, Cohen's kappa, ROC AUC, plus sensitivity and specificity for binary tasks. The confusion matrix is saved in `metrics.json` and plotted. Per-class precision and recall are not reported separately; macro-F1 and the confusion matrix cover them.

- **Baseline comparison.** Same split, plain ResNet recipe: accuracy 99.9%; this recipe: 99.9%, which is **the same** (1800 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** Grad-CAM heat maps on test images (`results/07_lung_colon_histopathology/gradcam.png`) show which regions drive each prediction; they are a sanity check, not proof of correct reasoning.

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** Stain-colour augmentation robustness test; Augmented-copy leakage discussion; Feature embeddings with UMAP.
<!-- /METHOD -->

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
