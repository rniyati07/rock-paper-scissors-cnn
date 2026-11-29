# Experiment log

## Phase 6 baseline

The owner completed the approved unaugmented baseline in Colab on a Tesla T4. [Experiment plan](07_EXPERIMENT_PLAN.md) · [Run instructions](../README.md#phase-6-owner-execution)

| Run ID | Status | Source and data identities | Completed epochs | Best epoch and validation macro F1 | Evidence and follow-up |
| --- | --- | --- | ---: | --- | --- |
| `baseline-001` | Complete, TP-08 and TP-14–TP-16 passed for Phase 6 | Git `3bbe02496aa0b145e5163dc2f3d9107090a35f9a` with verified source file hashes. Frozen Phase 4 split and preprocessing contract. | 15 | Epoch 12, **0.9878040869652303** | 1,531 train and 329 validation images per epoch. Epoch 12 validation accuracy 0.9878419453 and loss 0.0703858124. Epoch 15 training accuracy 1.0. |

- Source ZIP SHA-256 `786d51572b2014e6212c36299b45b76c3178d6520c99e5ad11028b96f054ff7a`
- Export ZIP SHA-256 `5de20548ea0ebd2b5f65a61529921e35beba067faf47728b76ed427109d0e82c`
- Selected `best.keras` SHA-256 `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b`
- Final `final.keras` SHA-256 `b95624ebdbebcd67eb7f52ff140e5737424c0e5337eee2c81d33db982290a98a`

The validated export is `artifacts/model/phase6/imports/baseline-001-export.zip`, with `local-verification.json` beside it. The export contains the history, epoch records, recovery log, curves, and both checkpoints. Input identities are recorded in `artifacts/model/phase6/input/input-audit.json`. The recovery record shows one fresh start. The owner resolved Pillow kernel compatibility and Drive authentication before completing the run. Local and Colab CPU scores agreed within `1e-5` with exact top-class agreement. [Test Plan](05_TEST_PLAN.md#phase-6-execution-evidence)
