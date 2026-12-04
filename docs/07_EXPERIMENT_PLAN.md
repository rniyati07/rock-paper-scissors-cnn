# Experiment plan

## Phase 6 baseline

The experiment establishes a reference for the approved CNN on the frozen development split. It will measure training and validation loss and accuracy and whole-validation macro F1 for 15 epochs. Use the approved 176,859-parameter architecture and the frozen Phase 4 preprocessing and class mapping. Start with seed 42 and freshly initialized weights. The run uses Adam at a constant learning rate of 0.001, sparse categorical cross-entropy, batch size 32, and augmentation disabled. [Baseline configuration](../configs/baseline.json) · [Phase 4 and 5 evidence](05_TEST_PLAN.md#phase-4-execution-evidence)

Run full epochs in hosted Colab. Use only the approved staging ZIP and a separately checksum-verified source ZIP. Verify Python and dependency pins, source identity, archive and member hashes, and 1,531 training and 329 validation rows before training. The test partition stays local. Use the shared decoder and dataset builder, keep validation in manifest order, and retain the final partial batch. There are 48 train and 11 validation batches per epoch.

## Metrics and checkpoint rule

Record loss and accuracy on each epoch. Evaluate all validation images once per epoch and aggregate the loss by example count. The confusion matrix uses true classes as rows and predicted classes as columns in Rock, Paper, Scissors order. For each class compute `2TP / (2TP + FP + FN)`, assigning zero when the denominator is zero. Average the three class scores to obtain macro F1. The epoch with the highest exact fraction wins. The earliest epoch wins an exact tie. Display rounding has no effect on selection.

Every completed epoch records its shuffle seed, confusion matrix, sample coverage, optimizer iterations, elapsed training and validation time, and checkpoint hash. When the runtime exposes GPU peak memory, record it as supporting resource evidence. Preserve checkpoints and evidence in the run's Drive directory. Resume only at the next uncommitted epoch after verifying the latest committed checkpoint, model weights, Adam state, and run identities. Preserve partial checkpoint files and identify all interrupted or failed attempts in the log.

## Acceptance

TP-08 verifies the filtered notebook inputs. TP-14 requires 15 consecutive complete epochs, finite metrics, matching sample coverage, correct checkpoint selection, and recovery evidence. TP-15 compares independent metric calculations within `1e-12` using the same predictions and labels. TP-16 compares the exported `best.keras` on local and hosted CPUs with the same validation PNG and preprocessing contract. Require exact top-class agreement and maximum absolute probability difference at most `1e-5`.

The Phase 6 baseline provides the reference for later controlled experiments. Model-quality and latency targets belong to the later pre-test gate. [Test Plan](05_TEST_PLAN.md)

## Phase 7 validation diagnostics

Replay the approved epoch-12 checkpoint locally on all 329 frozen validation images. Use a single CPU inference pass with the shared unaugmented preprocessing, frozen class mapping, manifest order, and batch size 32. Compare independent metrics on the same aligned scores at `1e-12` absolute and compare local macro F1 with the recorded Colab value at `1e-6` absolute. Review class support, confusion counts, the error gallery, and the archived learning curves. The export has one fixed Colab CPU reference for individual score comparison.

Select 12 images per class from sorted validation IDs with seed 42. The border probe replaces the top and bottom five rows of each normalized image with gray (`128/255`). The position probe shifts the image six pixels left and six pixels right in separate variants, extending the nearest edge pixels. Review each original–variant pair for gesture occlusion, clipping, or a visually ambiguous label. Record all 108 decisions with reasons for exclusions. Freeze the sample, settings, previews, and review before variant scoring.

Compare each eligible variant with its saved baseline scores. Report planned, eligible and excluded counts, predicted-class flips, and true-class score changes overall and per class. These checks measure sensitivity to a specified change on the reviewed sample. Treat possible explanations such as reliance on border cues as hypotheses. Rank any proposed follow-up by its observed evidence, the single factor to change, fixed controls, and expected validation effect. Future experiments require separate approval. [Test Plan](05_TEST_PLAN.md#phase-7-verification)

### Ranked hypotheses for Phase 8 review

1. **The transition into the gray border may contribute to the mask sensitivity.** The hard mask flipped 19 of 30 eligible predictions from correct to incorrect, including 10 of 10 Paper and 9 of 12 Scissors. In a future controlled comparison, vary the transition profile within the same five-row bands while holding the checkpoint, original images, band placement, outer gray level, preprocessing, and eligibility rules fixed. Compare flips and true-class score changes on pairs eligible under both profiles. A smaller drop with a gradual transition would support this hypothesis. The profiles also change pixel values within the bands, so the comparison would still leave uncertainty about which cues the model uses.
2. **Bounded translation during training might reduce score changes under small horizontal shifts.** Neither shift caused a label flip on 34 eligible pairs per direction. The left shift averaged −0.023638 and the largest individual decrease was −0.467624 on a Rock pair. This ranks below the border hypothesis because the observed effect was limited to scores. In a future controlled comparison, vary only bounded translation augmentation. Hold the split, architecture, optimizer, seed, epoch budget, and checkpoint rule fixed. Compare clean full-validation macro F1 and the score-drop distribution on shared eligible shift pairs. Smaller drops with comparable clean performance would support the hypothesis.

These candidates come from a small validation sample under limited capture conditions. They require separate experiment approval. [Measured results](08_EXPERIMENT_LOG.md#phase-7-validation-replay)

## Phase 8 controlled comparisons

The approved protocol compares the frozen Phase 6 baseline `baseline-001` with two independently registered runs. Each candidate starts from fresh weights. Run `gap-001` and then `translate-001` with the approved Phase 4 staged data, 1,531 train and 329 validation images, the frozen deterministic preprocessing and class mapping, seed 42, Adam at 0.001, sparse categorical cross-entropy, batch size 32, and a fixed 15-epoch budget. Train and validate in hosted Colab on a Tesla T4 using Python 3.13 and the pinned core packages. Keep the last partial batches, yielding 48 optimizer steps and 11 validation batches per epoch. Each candidate is compared to the baseline under these controls. Preserve the effective configuration, source member hashes, split and contract identities, actual GPU and runtime, checkpoints, epoch records, and all unsuccessful attempts. [Owner execution](../README.md#phase-8-owner-execution)

| Run ID | Single registered change | Validation question |
| --- | --- | --- |
| `gap-001` | Replace Flatten with global average pooling before the existing dense layers. Keep augmentation disabled. | Can a smaller head retain comparable clean validation macro F1? Does it change sensitivity to the reviewed border probes? |
| `translate-001` | Keep the baseline architecture and apply training-only horizontal and vertical translation bounded by `±0.04` of the respective dimension. Rotation, zoom, brightness and flip are disabled. | Does horizontal-shift sensitivity decrease on the shared eligible pairs while clean validation macro F1 remains comparable? |

Global average pooling averages each `12 × 18` spatial feature map into one scalar, giving 32 features per image where Flatten produces 6,912. This reduces the model from 176,859 to 11,739 trainable parameters while retaining the 24-unit dense layer. It also removes explicit spatial coordinates from the head, so the comparison measures the combined consequences of replacing that layer. Translation resamples the normalized tensor with bilinear interpolation and nearest-edge fill. The preview uses two training images per class sampled from sorted IDs with seed 42. Four deterministic near-bound variants cover the shift sign combinations. Owner review verifies gesture readability before source preparation for this run.

### Paired probes and generalization gaps

On the baseline checkpoint, compare the existing hard border mask against a gradual blend toward `128/255`, with weights `[1.0, 0.8, 0.6, 0.4, 0.2]` from the outermost row inward in the same top and bottom five-row bands. Review all 30 hard-mask-eligible cases and freeze the gradual decisions before scoring. Compare hard and gradual results on the same intersection of pairs eligible under both profiles. For every completed run, score the identical frozen Phase 7 hard-mask and shift pairs and Phase 8 gradual pairs. Report sample and exclusion counts, class flips, and true-class score changes per class and overall. Interpret the results as paired sensitivity measurements on the reviewed sample. Changing the transition also changes pixel values within the bands. The experiment cannot identify which individual visual cue produced an observed change.

Compare train and validation accuracy and loss at matched epochs and at each run's selected epoch. Online training metrics aggregate batches while weights update and reflect augmented inputs for `translate-001`. At each selected checkpoint, evaluate all 1,531 clean training images and 329 clean validation images with the same fixed weights and preprocessing to compare the clean gaps. Record class support, confusion counts, parameters, `.keras` size, and local CPU latency. Single-seed comparisons and restricted capture conditions limit conclusions about run variation and performance on unfamiliar images.

### Selection and pre-test review

Within each run, choose the checkpoint with the highest exact whole-validation macro F1 from its confusion matrix. An exact tie keeps the earliest epoch. Across comparable completed runs, rank by descending validation macro F1 quantized to six decimal places with ties to even. Then prefer fewer trainable parameters, followed by the lexicographically lower stable run ID. The baseline can win. Record full-precision values and the effective comparison keys. Keep failed, interrupted and neutral attempts in the log and require at least one comparable completed candidate for TP-18. Probe and resource results inform interpretation and the gate review. Selection uses validation macro F1 and the declared ties only.

The owner reviewed the development results and approved the accuracy, macro F1, per-class recall, latency, repeatability, and interface parity values on December 4, 2026. The validated TP-19 record binds the selected `baseline-001` epoch-12 checkpoint, class mapping, preprocessing, split, and reviewed evidence to the approved measurement protocol. Opening the reserved test partition requires separate Phase 9 authorization. [Phase 8 verification and approved values](05_TEST_PLAN.md#phase-8-verification)
