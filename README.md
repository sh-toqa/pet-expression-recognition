# 🐾 Pet Facial Expression Recognition

Classifying the emotion on a pet's face — **Angry, Happy, Sad or Other** — with convolutional neural networks in PyTorch.

The project implements **five classic CNN architectures from scratch** (VGG16, ResNet18, MobileNetV1, Inception V3, DenseNet121), trains them with data augmentation, and then compares them against **ImageNet transfer learning** on the same families.

![Results comparison](assets/results_comparison.png)

## Highlights

- **From-scratch implementations** of VGG16, ResNet18 (residual blocks), MobileNetV1 (depthwise-separable convs), Inception V3 (all five Inception module types + auxiliary classifier) and DenseNet121 (dense blocks + transition layers), using only `torch.nn` building blocks.
- **One shared training loop** for every model: Adam, `ReduceLROnPlateau`, early stopping with best-weight restore, and automatic handling of Inception's auxiliary loss.
- **Transfer learning** with ImageNet weights for ResNet18, DenseNet121, MobileNetV2, VGG16 and InceptionV3 (299×299), with partial fine-tuning of the last stage.
- **Evaluation**: accuracy, macro precision / recall / F1, per-class reports and confusion matrices for all 10 models.

## Dataset

[Pet's Facial Expression Image Dataset](https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset) — face images of dogs, cats, rabbits, hamsters, sheep, horses, birds and more, in four classes.

| Split | Images | Notes |
|---|---|---|
| Train | 1,000 | Balanced: 250 per class |
| Validation | 36 | |
| Test | 38 | |

<p align="center">
  <img src="assets/class_distribution.png" width="48%">
</p>

**Augmentation** (train only): random resized crop, horizontal flip, ±10° rotation, small translation/scale, colour jitter and occasional Gaussian blur. All inputs are normalised with ImageNet mean/std.

![Augmented samples](assets/augmented_samples.png)

## Results

Test-set results (%), sorted by macro-F1:

| Model | Training | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| **VGG16** | ImageNet transfer | 50.00 | **47.62** | 46.89 | **45.09** |
| DenseNet121 | ImageNet transfer | **52.63** | 43.30 | **47.27** | 43.88 |
| ResNet18 | ImageNet transfer | **52.63** | 45.91 | **47.27** | 42.96 |
| MobileNetV2 | ImageNet transfer | 47.37 | 38.93 | 42.95 | 38.15 |
| InceptionV3 | ImageNet transfer | 39.47 | 34.70 | 37.80 | 35.62 |
| VGG16 | From scratch | 36.84 | 35.78 | 33.94 | 32.92 |
| MobileNetV1 | From scratch | 31.58 | 30.48 | 30.08 | 30.05 |
| ResNet18 | From scratch | 36.84 | 42.22 | 32.95 | 28.86 |
| DenseNet121 | From scratch | 28.95 | 25.69 | 25.45 | 24.31 |
| InceptionV3 | From scratch | 23.68 | 10.42 | 20.68 | 12.43 |

*Precision, recall and F1 are macro-averaged. Chance level is 25%.*

<p align="center">
  <img src="assets/vgg16_scratch_confusion_matrix.png" width="45%">
  <img src="assets/vgg16_tl_confusion_matrix.png" width="45%">
  <br><em>VGG16 confusion matrix: from scratch (left) vs. ImageNet transfer learning (right)</em>
</p>

### Key findings

- **Transfer learning roughly doubles performance.** The best scratch model reaches 32.9% macro-F1; the best pretrained model reaches 45.1%. Every pretrained model beats every scratch model on F1.
- **With 1,000 images, capacity hurts.** The deepest scratch models (Inception V3, DenseNet121) perform worst; they can't learn useful features from so little data.
- **Angry and Sad are the easiest classes**; **Other** — a heterogeneous catch-all — is rarely recognised by any model.
- **Fine-tuned models overfit within a few epochs** (training loss falls toward 0.1 while validation loss rises), which makes early stopping essential.

![VGG16 transfer learning training curves](assets/vgg16_tl_training_curves.png)

### Limitations

The validation and test sets are very small (36 and 38 images), so one image moves accuracy by about 2.6 points; gaps of a few points between models are within noise. All results come from a single seed.

## Project structure

```
.
├── pet_expression_cnn.ipynb   # Full pipeline: data → models → training → evaluation
├── requirements.txt
├── assets/                    # Figures used in this README
└── README.md
```

The notebook is organised as:

1. **Setup** — imports, seeding, dataset download via `kagglehub`
2. **Data** — splits, class balance, augmentation pipeline
3. **Training utilities** — shared `train_model`, `evaluate_model`, `run_experiment`
4. **Architectures from scratch** — the five networks plus a shape/parameter sanity check
5. **Training from scratch** — results for each model
6. **Transfer learning** — ImageNet-pretrained models with partial fine-tuning
7. **Results & takeaways**

## Getting started

**Google Colab (recommended).** Open the notebook in Colab, set *Runtime → Change runtime type → T4 GPU*, and *Run all*. The dataset downloads automatically through `kagglehub`.

**Locally:**

```bash
git clone https://github.com/sh-toqa/pet-expression-recognition
cd pet-expression-recognition
pip install -r requirements.txt
jupyter notebook pet_expression_cnn.ipynb
```

A CUDA GPU is strongly recommended; training all 10 models on CPU is very slow. `kagglehub` may ask for Kaggle credentials on first use.

## Future work

- Deeper fine-tuning with discriminative learning rates; MixUp/CutMix and label smoothing
- k-fold cross-validation over train + validation for more reliable model selection
- Modern backbones (EfficientNet, ConvNeXt, ViT / CLIP features) and test-time augmentation

## Acknowledgements

Built for the Computer Vision course (Computer and Communications Engineering), Faculty of Engineering, Alexandria University. Dataset by Ansh Tanwar on Kaggle.
