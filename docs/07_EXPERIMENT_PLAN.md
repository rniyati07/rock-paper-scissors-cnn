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
