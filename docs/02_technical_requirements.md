# Technical requirements

The project uses Python 3.13, TensorFlow/Keras, Pillow and NumPy for image classification, with Jupyter for explanation, Pytest for deterministic checks, and Gradio for the local demo. Windows runs data preparation, evaluation and inference. Hosted Colab runs full training and training-time validation with compatible pinned packages and recorded device details. Keep reusable code in `src/rps/`, settings in `configs/`, and raw data, unfiltered manifests, credentials and model exports out of Git. [Core pins](../requirements.txt) · [UI pins](../requirements_ui.txt)

## Dataset design

The sole source is DrGFreeman’s CC BY-SA 4.0 Rock–Paper–Scissors Images. The approved archive contains 4,376 RGB PNG entries at 300 × 200 pixels, plus two identical README copies. Full decoding and the source folders establish eligibility and labels. The two image trees contain 2,188 exact file and decoded-pixel pairs. Retain one representative per pair and record the lineage of every copy. The measured eligible counts are 726 Rock, 712 Paper and 750 Scissors. The published class counts differ, so the inventory preserves source labels and records the discrepancy. [Dataset validation](04_evaluation_report.md#data-and-environment-verification)

Record archive provenance and SHA-256, verify safe unique extraction paths, and retain the original archive. Account for each entry, documenting exclusions, anomalies, and any reviewed changes. A perceptual hash flags possible near duplicates for visual review. Keep confirmed duplicates and ascertainable capture sessions together. The approved conservative same-label links produced 2,087 groups. No trusted session identifiers were available.

EDA covers class counts, geometry and channels, pixel and brightness distributions, border color, pose and framing, quality, labels and repeats. Before split freeze, archive-wide work is limited to curation and descriptive checks. After freeze, use training images for model-facing data decisions, validation for comparison, and the reserve only for separately approved final evaluation.

| Split | Rock | Paper | Scissors | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 508 | 498 | 525 | 1,531 |
| Validation | 109 | 107 | 113 | 329 |
| Test | 109 | 107 | 112 | 328 |

Seed 42 targets a 70:15:15 allocation. Group integrity and class coverage take priority. Require zero cross-split overlap by image ID, group ID, file hash and decoded-pixel hash. Recompute the canonical manifest to check reproducibility. Colab gets a sealed ZIP with the 1,860 training and validation rows and images. Test images, test labels and the full manifest stay local. [Data configuration](../configs/dataset/drgfreeman_rps_v1.json)

## Preprocessing contract

Decode, apply EXIF orientation where present, convert to RGB, resize with bilinear interpolation while preserving aspect ratio, and pad centrally with gray value 128. Divide by 255 once to obtain a 96 × 144 × 3 float32 tensor in `[0,1]`. Class IDs are Rock 0, Paper 1 and Scissors 2. Use the same deterministic path across runtimes and interfaces. Seed training shuffle, preserve evaluation order, and keep partial batches.

Augmentation is training-only and off for the baseline. Reviewed options are ±5° rotation, ±4% translation, ±5% zoom and ±0.04 brightness on the normalized scale. Horizontal flip is disabled. Review training previews for clipping and lost gesture cues before enabling transforms. The registered translation experiment uses only translation, with bilinear resampling and nearest-edge fill.

## CNN architecture and training

| Stage | Shape after stage | Parameters |
| --- | --- | ---: |
| 3 × 3 convolution, ReLU, 2 × 2 max pool | 48 × 72 × 16 | 448 |
| 3 × 3 convolution, ReLU, 2 × 2 max pool | 24 × 36 × 24 | 3,480 |
| 3 × 3 convolution, ReLU, 2 × 2 max pool | 12 × 18 × 32 | 6,944 |
| Flatten and dense ReLU | 24 | 165,912 |
| Softmax | 3 | 75 |
| **Total** | | **176,859** |

Same-padding convolutions use stride 1 and the pools halve the spatial dimensions. The first three blocks learn local features. Flatten preserves their spatial positions for the dense head, which contains most of the weights. The GAP variant averages each feature channel and reduces the model to 11,739 parameters.

Train from fresh seeded weights, with He normal for ReLU layers, Glorot uniform for softmax, and zero biases. Use Adam at 0.001 with betas 0.9 and 0.999 and epsilon `1e-7`, sparse categorical cross-entropy on probabilities, batch size 32 and 15 epochs. Early stopping, scheduling, dropout, weight decay and batch normalization are disabled. Record the seed, revisions, input identities, device, settings, full epoch history and checkpoint hashes. Resume only from verified committed weights and optimizer state. [Baseline configuration](../configs/training/baseline.json)

## Selection, evaluation and inference

For each class, F1 is `2TP/(2TP+FP+FN)`, with zero for a zero denominator. Macro F1 averages the three classes equally. Compute it from the full split, with true classes as confusion matrix rows and predictions as columns. Choose the epoch with highest exact validation macro F1, keeping the earliest exact tie. Compare completed runs using macro F1 rounded to six decimals with ties to even, then fewer trainable parameters, then lexicographically lower run ID. Keep controls and probe coverage identical and record unsuccessful and neutral attempts.

Export a verified `.keras` checkpoint, run history, settings and metadata. Bind selection, checkpoint, preprocessing, class mapping, frozen split and numerical targets before reserve access. Verify development score portability on local CPU and compare interface scores before rounding. CLI and Gradio accept PNG, JPG and JPEG up to 10 MiB and 24 megapixels and surface clear input or startup errors. The shared predictor validates the model and approval chain before use. [Approved targets](04_evaluation_report.md#approved-targets) · [Inference setup](05_user_guide.md#inference-prerequisites)
