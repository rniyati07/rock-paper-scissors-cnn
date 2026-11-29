# Phase 5 · CNN architecture design

The approved baseline uses the Phase 4 input contract of 96 × 144 × 3 RGB float32 values in `[0,1]`. The shared preprocessing module performs normalization once. The model receives the normalized tensor directly and returns three softmax scores in Rock, Paper, Scissors order. [Phase 4 evidence](05_TEST_PLAN.md#phase-4-execution-evidence)

## Architecture

Three 3 × 3 convolution blocks learn increasingly combined edges and contours. Each max pool halves height and width. The final feature map preserves a 12 × 18 spatial grid, with a nominal 22 × 22 input receptive field per pooled feature. Flattening retains the positions of those features for the narrow dense head. [Technical design](02_TRD.md#9-preliminary-cnn-architecture)

| Layer | Kernel / stride / padding | Activation | Shape without batch | Trainable parameters |
| --- | --- | --- | --- | ---: |
| RGB input | — | — | 96 × 144 × 3 | 0 |
| Conv 1 | 3 × 3 / 1 / same | ReLU | 96 × 144 × 16 | 448 |
| Max pool 1 | 2 × 2 / 2 / valid | — | 48 × 72 × 16 | 0 |
| Conv 2 | 3 × 3 / 1 / same | ReLU | 48 × 72 × 24 | 3,480 |
| Max pool 2 | 2 × 2 / 2 / valid | — | 24 × 36 × 24 | 0 |
| Conv 3 | 3 × 3 / 1 / same | ReLU | 24 × 36 × 32 | 6,944 |
| Max pool 3 | 2 × 2 / 2 / valid | — | 12 × 18 × 32 | 0 |
| Flatten | — | — | 6,912 | 0 |
| Dense | — | ReLU | 24 | 165,912 |
| Class scores | — | Softmax | 3 | 75 |
| **Total** | | | | **176,859** |

A convolution uses `(kernel height × kernel width × input channels + 1) × output channels` parameters. A dense layer uses `(input units + 1) × output units`. The additional term accounts for one bias per output channel or unit.

The 24-unit layer limits the size of the flatten head, which still holds about 94% of parameters and carries most of the overfitting risk. Widening the three blocks to 16, 32, and 64 filters would increase the count to 355,459. Global average pooling with the approved convolutional widths and the same dense width would reduce it to 11,739 and average away explicit feature positions. It remains a later controlled comparison.

## Approved baseline settings

| Setting | Value and rationale |
| --- | --- |
| Initialization | Seed 42 with distinct per-layer seeds. He normal for ReLU layers, Glorot uniform for the output layer, and zero biases. |
| Loss | Sparse categorical cross-entropy on the softmax scores with `from_logits=False`. Integer class IDs are Rock 0, Paper 1, and Scissors 2. |
| Optimizer | Adam at a constant learning rate of 0.001 with betas 0.9 and 0.999 and epsilon `1e-7`. |
| Training budget | Batch size 32 and 15 epochs in Phase 6. Retain partial batches. Early stopping and a learning-rate schedule are disabled. |
| Regularization | Baseline augmentation, dropout, weight decay, and batch normalization are disabled. Variants belong to later controlled experiments. |
| Metrics | Track loss and sparse categorical accuracy. Use macro F1 over the entire validation split for Phase 6 checkpoint selection. Register the tie rule in Phase 6 before training. |

The owner approved `configs/baseline.json` in place of the proposed YAML filename. It follows the data configuration format and uses the standard library parser. The configuration records training settings for Phase 6. [Baseline configuration](../configs/baseline.json)

## Phase 5 evidence

TP-12 covers the architecture, parameter count, frozen input and class contracts, seeded initialization, and sparse loss on synthetic forward-pass fixtures. TP-13 compares signatures, class indices, and finite unrounded scores on local CPU. The smoke run uses the existing training reference from the checksum-verified Phase 4 ZIP. The same-runtime reload tolerance is `1e-6` absolute. The softmax sum uses the same absolute bound for float32 rounding.

`untrained.keras` is the Phase 5 serialization artifact. Its evidence covers the untrained architecture and save/reload behavior. Trained-model evaluation begins in later approved phases. [Owner run instructions](../README.md#phase-5-owner-execution)

The owner-run verification passed TP-12 and TP-13. The summary confirms 176,859 trainable parameters and the saved CPU smoke report records a reload difference of 0.0. The artifact checksum matched the report. [Phase 5 execution evidence](05_TEST_PLAN.md#phase-5-execution-evidence)
