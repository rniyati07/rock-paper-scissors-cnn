# Evaluation report

**Selected model:** `baseline-001`, epoch 12, 176,859 trainable parameters and a 2,167,673-byte checkpoint. The final evaluation and local interface phases closed with owner approval on December 4, 2026. The owner accepted TP-23 and formally closed Phase 11 and CNN v1 on December 5, 2026.

## Data and environment verification

| Checks | Recorded result |
| --- | --- |
| TP-01–02 · Setup and learning | Python 3.13 and matching core pins were verified on Windows and Colab. The hosted GPU matrix product was `[[11.]]` on `GPU:0`. Installing Jedi 0.20.1 resolved a Colab-specific dependency issue. Hosted `pip check` passed and the in-runtime model reload difference was 0.0. Windows CPU portability and notebook execution passed. |
| TP-03–06 · Data and EDA | The archive and raw copy matched. All 4,376 RGB PNG entries reconciled to 2,188 eligible images and 2,188 exact-copy exclusions with source labels preserved. The owner accepted the published-count discrepancy. The perceptual and visual review covered 36 of 75 image cases and 40 of 128 pair cases, with 88 unreviewed same-label pairs conservatively linked. The final 2,087 groups had no mixed labels. Two EDA runs matched all 46 outputs. |
| TP-07–11 · Split and input pipeline | The split contains 1,531 train, 329 validation and 328 test images, with exact regeneration and zero overlap by image ID, group, file hash and pixel hash. Colab contained 1,860 development images. Fixed-reference preprocessing difference was 0.0 against `1e-5`. Training previews, label alignment and augmentation boundaries passed. |
| TP-12–17 · Model and baseline | The shape, parameter count, finite outputs, and serialization checks passed. Untrained same-runtime score difference was 0.0 against `1e-6`. The trained baseline export reloaded locally and full validation matched the archived confusion counts and macro F1. |

The Phase 1 hosted export matched the Windows CPU top class, with a maximum score difference of `1.49011612e-8` against `1e-5`. The split-stage upload checksum matched after transfer completed, and installing the pinned Pillow 13.0.0 resolved the hosted version difference. Border pixels were predominantly green for every class, with median green-dominant shares near 91%. No trusted capture-session links were available. The approved grouping reduces known duplicate leakage and leaves uncertainty about related captures. [Validation summary](../artifacts/dataset/drgfreeman_rps/kaggle_release_01/validation/validation.json)

## Controlled comparisons

The two candidates used the same frozen data, seed, optimizer and 15-epoch budget. Each changed one factor. Every comparison used the same 126 eligible diagnostic pairs.

| Run | Epoch | Validation accuracy | Loss | Macro F1 | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 12 | 98.7842% | 0.070386 | 0.987804 | 176,859 |
| Translation only | 12 | 98.7842% | 0.062422 | 0.987653 | 176,859 |
| Global average pooling | 15 | 94.2249% | 0.178327 | 0.941938 | 11,739 |

Translation narrowed the clean accuracy gap from 1.216 to 0.497 percentage points and reduced validation loss. It had two left-shift flips versus zero for the baseline. GAP cut parameters by 93.4% and showed little median CPU latency change, with lower validation F1. For the same 28 baseline images, a gradual border treatment reduced flips from 19 to 7. The treatments change pixel values and transition profiles together, so these probes measure sensitivity without establishing a cause.

TP-18 passed. The registered six-decimal rule ranked the baseline first. The TP-19 freeze verified the selected export, embedded checkpoint and all 28 reviewed evidence hashes. The checkpoint SHA-256 is `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b`. The pre-test approval binds the model to the frozen data and protocol. [Comparison](../artifacts/experiments/registered_comparison_01/comparison.md) · [Approval](../artifacts/experiments/registered_comparison_01/pretest_approval.json)

## Approved targets

| Measure | Approved threshold | Recorded result |
| --- | --- | --- |
| Held-out accuracy and macro F1 | Both ≥ 0.97 | 96.3415% and 0.963545, both missed |
| Recall per class | ≥ 0.94 | All three met |
| Intel Core i5-1335U CPU latency | Median ≤ 50 ms, nearest-rank p95 ≤ 100 ms | 8.4507 ms and 9.4056 ms |
| Independent metric agreement | Absolute difference ≤ `1e-12` | Maximum `1.11e-16` |
| Windows–Colab full validation macro F1 | Absolute difference ≤ `1e-6` | 0.0, identical confusion counts |
| Colab CPU fixed reference | Exact class, score difference ≤ `1e-5` | Exact class, maximum `1.19e-7` |
| Local repeatability and interface parity | Exact class, score difference ≤ `1e-6` | Exact class and 0.0 difference |

CPU timing covered file open, preprocessing and prediction after model load. It used 10 warm-ups and three passes over the first 10 sorted validation IDs per class, for 90 timed batch-one calls.

## Held-out evaluation

TP-20 technical verification passed on all 328 manifest-aligned predictions. Accuracy was 316/328. Macro precision was 0.964753, macro recall 0.963598 and loss 0.229632. Validation loss was 0.070386 and accuracy fell by 2.44 percentage points on the reserve. The owner approved closure with both quality misses recorded.

| True class | Precision | Recall | F1 | Support | Predicted Rock / Paper / Scissors |
| --- | ---: | ---: | ---: | ---: | --- |
| Rock | 0.990476 | 0.954128 | 0.971963 | 109 | 104 / 5 / 0 |
| Paper | 0.913043 | 0.981308 | 0.945946 | 107 | 1 / 105 / 1 |
| Scissors | 0.990741 | 0.955357 | 0.972727 | 112 | 0 / 5 / 107 |

AI-assisted review covered all 12 errors. Ten were Rock or Scissors predicted as Paper and five errors had a top score of at least 0.98. Side-on hands, sleeves and tight framing appeared in several errors. Limited capture conditions, unknown sessions, one training seed and uncalibrated softmax scores limit generalization. [Learning curves](assets/learning_curves.png) · [Confusion matrix](assets/test_confusion_matrix.png) · [Completion record](../artifacts/evaluation/final/baseline_001_epoch_12/completed.json)

## Final minimized regression

TP-21–22 passed, including the owner’s browser review. Background normalization and foreground cropping were retired after exploratory findings. The accepted version preserves the original predictor.

On December 5, 2026, the final regression passed **144 tests in 192.34 seconds**, with zero failures, zero skips and 30 deprecation warnings. `pip check` passed. With only the 60 retained artifacts, the predictor, CLI and live Gradio returned identical classes and scores for four development fixtures, including EXIF JPEG. Corrupt input, an incompatible bundle and concurrent sessions were checked. The parity SHA-256 was `d263e2eca6703af9cdf69df3920439d5f62c36427edd42158b5bdafa538168b0`. [Parity record](../artifacts/verification/inference/accepted_rollback/parity.json) · [Detailed historical evidence](05_user_guide.md#historical-replay)

## TP-23 handoff verification

On December 5, 2026, a fresh Windows Python 3.13.3 environment installed both pinned requirements files and passed `pip check`. The focused inference and hosted-export reload suite recorded **18 passed in 71.50 seconds**, zero failures or skips, and 13 dependency deprecation warnings. All four development fixtures had exact class and score agreement through the predictor, CLI, and live Gradio endpoint. The parity report matched the accepted record byte for byte. The fresh CPU bundle check matched the Colab reference class with a maximum score delta of `1.1920928955078125e-7` against `1e-5`.

The sealed development stage contained 1,860 images. The validation replay reproduced all 329 classes and macro F1 **0.987804086965**, with maximum score delta `4.172325134277344e-7` against `1e-6`. Independent metric agreement was exact. The approved selection ranked first under the registered rule. All 28 archived comparison members and all nine original training source members matched. The training revision is `3bbe02496aa0b145e5163dc2f3d9107090a35f9a`. The tested handoff is the working tree based on `a27b6f3`, identified by its 41-file checksum manifest.

The original Phase 9 outcomes were carried forward from the approved report. TP-23 used development fixtures and the frozen inference approval chain. The evidence bundle identifies the dataset, split, configuration, checkpoint, runtime, and tested files. [Handoff traceability](03_implementation_plan.md#handoff-traceability) · [Saved verification records](05_user_guide.md#tp-23-handoff-check)

## Final acceptance

On December 5, 2026, the project owner accepted the TP-23 verification results and authorized formal closure. CNN v1 is complete with the frozen `baseline-001` epoch-12 checkpoint and the existing acceptance evidence for AC-01–AC-05. Held-out accuracy **96.3415%** and macro F1 **0.963545** remain below their approved **0.97** floors. The acceptance preserves those documented misses and the original thresholds. [Requirements traceability](03_implementation_plan.md#handoff-traceability)

The evaluation reflects a single training seed and limited capture conditions. Unknown capture sessions leave residual leakage risk, and the softmax outputs remain uncalibrated. The four development fixtures establish interface parity for the tested formats. [Held-out results and limitations](#held-out-evaluation)
