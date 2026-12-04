# Rock–Paper–Scissors CNN final report

**Phase 9 closed on December 4, 2026.** TP-20 technical verification passed. The owner accepted the documented accuracy and macro F1 shortfalls and retained frozen `baseline-001` epoch 12. Both 0.97 floors remain recorded as unmet. [Test Plan](05_TEST_PLAN.md#phase-9-verification)

## Model and evaluation scope

The selected model is the custom CNN from run `baseline-001`, epoch 12. The checkpoint SHA-256 is `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b`. It ranked first in the registered comparison with 325/329 validation predictions correct and macro F1 of 0.987804. The Phase 9 evaluation uses the frozen 328-image reserve from the DrGFreeman dataset on a local CPU. [Experiment Log](08_EXPERIMENT_LOG.md#phase-8-registered-attempts) · [Dataset Design](03_DATASET_DESIGN.md)

## Held-out performance

The owner-authorized first held-out run completed on December 4, 2026. It produced 328 distinct, manifest-aligned predictions in 11 batches, with eight images in the final batch. All class supports and confusion counts matched an independent calculation from the saved unrounded scores. The largest classification metric difference was `1.1102230246251565e-16` against the approved `1e-12` tolerance.

| Metric | Frozen validation (329 images) | Held-out test (328 images) | Test target |
| --- | ---: | ---: | --- |
| Accuracy | 98.7842% (325/329) | 96.3415% (316/328) | 97%, missed |
| Macro precision | 0.987927 | 0.964753 | |
| Macro recall | 0.987870 | 0.963598 | |
| Macro F1 | 0.987804 | 0.963545 | 0.97, missed |
| Mean sparse cross-entropy | 0.070386 | 0.229632 | |

| Held-out class | Precision | Recall | F1 | Support | Recall target |
| --- | ---: | ---: | ---: | ---: | --- |
| Rock | 0.990476 | 0.954128 | 0.971963 | 109 | 0.94, met |
| Paper | 0.913043 | 0.981308 | 0.945946 | 107 | 0.94, met |
| Scissors | 0.990741 | 0.955357 | 0.972727 | 112 | 0.94, met |

Each macro average gives equal weight to the three classes. Precision, recall, and F1 use zero when their denominator is zero. The confusion matrix rows are true classes and columns are predicted classes. [Confusion matrix figure](../artifacts/model/phase9/baseline-001-epoch12/confusion-matrix.png)

| True class | Rock | Paper | Scissors |
| --- | ---: | ---: | ---: |
| Rock | 104 | 5 | 0 |
| Paper | 1 | 105 | 1 |
| Scissors | 0 | 5 | 107 |

### Generalization

Compared with validation at epoch 12, held-out accuracy fell by **2.44 percentage points** and macro F1 by **0.02426**. Held-out loss rose from **0.070386** to **0.229632**. The learning curves show rapidly improving training and validation performance early in training. By epoch 12, training accuracy reached 100%, and validation accuracy was 98.7842%. Later epochs further reduced training loss while validation macro F1 stayed near its epoch-12 level. The train, validation, and held-out differences describe these frozen populations and one training seed. [Archived learning curves](../artifacts/model/phase9/baseline-001-epoch12/learning-curves.png)

## Efficiency and reproducibility

The model has **176,859 parameters** and its `.keras` checkpoint occupies **2,167,673 bytes**. The run used `.venv313` on Windows 11 with the Intel Core i5-1335U at `/CPU:0`. The recorded versions were Python 3.13.3, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, Pillow 13.0.0, and Matplotlib 3.11.2.

| Approved CPU check | Observed | Outcome |
| --- | --- | --- |
| Batch-one median ≤ 50 ms | 8.4507 ms | Met |
| Batch-one nearest-rank p95 ≤ 100 ms | 9.4056 ms | Met |
| Local repeatability, exact top class and score delta ≤ `1e-6` | Exact top classes, 0.0 score delta | Met |
| Colab CPU fixed reference, exact top class and score delta ≤ `1e-5` | Exact top class, `1.1920928955078125e-7` maximum delta | Met |
| Windows–Colab validation macro F1 delta ≤ `1e-6` | 0.0 with identical confusion counts | Met |

Timing used 10 warm-ups and three passes over the first 10 sorted validation IDs per class. It covered file open, decoding, preprocessing, inference, and extraction of unrounded scores after model preload. The 90 timings describe this CPU run. The Colab per-image check covers one fixed development image. CLI and Gradio interface parity belongs to Phase 10. [Approved protocol](05_TEST_PLAN.md#approved-tp-19-values)

The audit verified the pinned approval and selection, baseline export and embedded checkpoint, raw archive, development stage, frozen manifest, contract, preprocessing source, and class mapping. It confirmed the 328 test file hashes and prediction IDs and matched the archived `history.csv` byte-for-byte. [Input verification](../artifacts/model/phase9/baseline-001-epoch12/input-verification.json) · [Benchmark](../artifacts/model/phase9/baseline-001-epoch12/benchmark.json)

## Error review and limitations

An AI-assisted visual review covered all 12 errors in the local gallery. Ten errors were predictions of Paper, split evenly between true Rock and true Scissors. Paper therefore had the highest recall and the lowest precision. Several Rock errors show a side-on or partly sleeve-covered fist. Several Scissors errors show similar horizontal two-finger poses near the lower edge. The two Paper errors include a downward-oriented hand and a spread hand with a finger partly out of frame. Five errors had a winning softmax score of at least 0.98. These examples document framing and pose variation and some strongly scored mistakes. A causal explanation would require a controlled comparison. [Local error gallery](../artifacts/model/phase9/baseline-001-epoch12/misclassifications.png)

The green background and limited lighting and capture variation restrict the measured generalization. Grouping and duplicate review reduce overlap risk, and unavailable capture-session identities leave possible dependence between splits. Softmax scores are uncalibrated. The frozen checkpoint, split, and thresholds remain the identities for this result.

## Evidence and approval

The owner reported **120 regression tests passed, one expected optional Phase 1 skip, and 20 warnings in 11.93 s**. The first held-out evaluator exited **0** with `verification_status: passed` and `targets_passed: false`. The closure review matched all 12 published evidence hashes and the frozen checkpoint and targets against TP-19. The completion record SHA-256 is `bbbac3bd7d8e6e2f76e23806a6733c31f1351f138b6febc593b80f8c02a0b7f2`. The owner approved closure with both target misses documented. Phase 10 awaits separate authorization. [Completion record](../artifacts/model/phase9/baseline-001-epoch12/completed.json) · [TP-20 evidence](05_TEST_PLAN.md#phase-9-verification)
