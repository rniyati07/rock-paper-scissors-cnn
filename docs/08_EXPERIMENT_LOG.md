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

## Phase 7 validation replay

The owner-run Windows CPU replay of `baseline-001` at epoch 12 matched Colab macro F1 on all 329 validation images. The replay recorded its Git head, source hashes, notebook workflow hash, and runtime separately from the archived Phase 6 identities. The notebook workflow hash covers the ordered cell sources through scoring. Execution outputs and the editable final review cell are outside that hash.

On December 1, 2026, the owner authorized AI-assisted visual review of all 108 planned pairs and local notebook execution. The frozen review excluded 10 pairs with recorded reasons. Six were mask pairs and two came from each shift. The initial freeze rejected a mismatched supplied checksum. The verified plan digest `590b99c913d9a7c0436d9e5041c320ea2d4cc69545dc5fc911898e3518c80900` matched the replay record, and all three preview hashes matched the plan. The corrected notebook execution froze the review before scoring the 98 eligible pairs. The score delta is variant minus original for the true class.

| Variant | Eligible | Class flips | Mean true-class score delta |
| --- | ---: | ---: | ---: |
| Top/bottom mask | 30 | 19 | −0.616285 |
| Shift left | 34 | 0 | −0.023638 |
| Shift right | 34 | 0 | +0.000881 |

The mask flipped all 10 eligible Paper examples to Rock and 9 of 12 eligible Scissors examples to Paper. None of the 8 eligible Rock examples flipped. This is evidence of sensitivity to the tested mask on the reviewed sample. The report and execution evidence remain in `artifacts/model/phase6/validation/baseline-001/`. The owner approved Phase 7 closure on December 1, 2026. [Ranked hypotheses](07_EXPERIMENT_PLAN.md#ranked-hypotheses-for-phase-8-review) · [Test Plan](05_TEST_PLAN.md#phase-7-verification)

## Phase 8 registered attempts

The owner completed both registered Colab runs and authorized the local Step 6 comparison on December 4, 2026. `baseline-001` remains the frozen Phase 6 reference. A Phase 7 source snapshot is retained locally at `artifacts/model/phase8/provenance/phase7-source.zip` with verified SHA-256 `39f3ae1b21aef6de3976219856d949232e207199918ad83f1f65ebcec549ce60`. [Experiment protocol](07_EXPERIMENT_PLAN.md#phase-8-controlled-comparisons) · [Owner execution](../README.md#phase-8-owner-execution)

| Run ID | Registered factor | Status | Verified export SHA-256 |
| --- | --- | --- | --- |
| `gap-001` | Global average pooling replaces Flatten | Completed, locally verified | `717b5c31fd1765739893fe73653905108a49895dfbcb6323b8fa70454d7d9f25` |
| `translate-001` | Training-only bounded translation | Completed, locally verified | `d4ce1efb2e10789bdf39fcc0301b5205a8890da837b5ca62209f8ca07ed879e9` |

The input audits and exports agree on source hashes, stage, split and contract. Both candidates used Python 3.13.16 on a Tesla T4, with the same package pins as the local Python 3.13.3 CPU runtime. The validation macro F1 and confusion counts matched Colab for every run, and the maximum independent metric delta was 0. Both candidate CPU references matched the archived top class, Paper, with maximum score deltas of `5.22e-8` for GAP and `6.03e-12` for translation. The baseline reference uses the saved Phase 6 CPU parity record, which measured `1.19e-7`. All three are below `1e-5`.

### Local comparison results

| Run | Selected epoch | Validation accuracy | Validation loss | Macro F1 | Clean accuracy gap (pp) | Clean loss gap | Parameters | Checkpoint bytes | CPU median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-001` | 12 | 325/329 (98.7842%) | 0.070386 | 0.987804 | 1.216 | 0.066635 | 176,859 | 2,167,673 | 26.20 / 34.14 |
| `translate-001` | 12 | 325/329 (98.7842%) | 0.062422 | 0.987653 | 0.497 | 0.040475 | 176,859 | 2,167,673 | 27.12 / 39.89 |
| `gap-001` | 15 | 310/329 (94.2249%) | 0.178327 | 0.941938 | 2.640 | 0.032197 | 11,739 | 186,219 | 26.17 / 39.03 |

The clean accuracy gap is training minus validation, in percentage points. The clean loss gap is validation minus training. Timing includes file opening, preprocessing and prediction on the Intel Core i5-1335U. Three passes on the same 30 images produced identical unrounded scores for each model.

| Run | Rock F1 | Paper F1 | Scissors F1 | Confusion matrix |
| --- | ---: | ---: | ---: | --- |
| `baseline-001` | 0.986425 | 0.985915 | 0.991071 | `[[109,0,0],[2,105,0],[1,1,111]]` |
| `translate-001` | 0.981651 | 0.981308 | 1.000000 | `[[107,2,0],[2,105,0],[0,0,113]]` |
| `gap-001` | 0.959641 | 0.911628 | 0.954545 | `[[107,2,0],[7,98,2],[0,8,105]]` |

Rows are true classes, columns are predicted classes, and both use Rock, Paper, Scissors order. Supports are 109, 107 and 113. Per-class precision, recall and full-precision F1 are in the per-run `metrics.json` files.

| Run | Hard mask flips / 30 | Gradual mask flips / 28 | Left shift flips / 34 | Right shift flips / 34 |
| --- | ---: | ---: | ---: | ---: |
| `baseline-001` | 19 | 7 | 0 | 0 |
| `translate-001` | 18 | 6 | 2 | 0 |
| `gap-001` | 16 | 11 | 3 | 0 |

- **GAP achieved compression.** It cut parameters by 93.4% and checkpoint bytes by 91.4%. Median latency was about the same and p95 was 4.89 ms higher in this benchmark. Its validation F1 trailed throughout the matched epochs and reached its own best at epoch 15 within the fixed budget. The larger clean accuracy gap and higher losses show the trade-off. Paper recall fell to 91.59% and Scissors recall to 92.92%. Its hard-mask flip count was lower, but clean predictions were already wrong on five of those 30 examples, and it flipped more often on the gradual mask and left shift.
- **Translation narrowed both clean gaps and lowered validation loss.** It kept the baseline's correct count while trading two missed Scissors predictions for two missed Rock predictions, resulting in slightly lower macro F1. At epoch 15 both runs were below their own epoch-12 F1. Translation's online training curve includes augmented images, while the clean gap compares unaugmented images at each selected checkpoint. On the left shift it changed two correct Rock predictions to Paper and lost more true-class score on average (−0.038576 versus −0.023638). Both runs had zero right-shift flips, so the left-shift result leaves the intended robustness improvement unsupported on this panel.
- **The border transition mattered on the tested inputs.** On the same 28 eligible baseline cases, hard-to-gradual flips fell from 19 to 7 and the mean true-class score drop shrank from −0.645068 to −0.290510. The gradual mask changes both the transition and the pixels retained in the band. These probes are sensitivity measurements from a small, single-seed development comparison with restricted capture conditions.

**Approved selection · `baseline-001` epoch 12.** Its six-decimal macro F1 ranking key of 987804 was highest, ahead of translation at 987653 and GAP at 941938. The baseline met every development readiness check. Step 6 exited 0 and wrote the reviewed selection, comparisons, matched-epoch plots, and per-run metrics and raw timings under `artifacts/model/phase8/comparison/`.

On December 4, 2026, the owner approved TP-19 and Phase 8 closure after the final evidence audit. The freeze command verified the selection hash, 28 evidence files, the export and embedded checkpoint. It published `artifacts/model/phase8/pretest-approval.json` with SHA-256 `2cd6e87ba666e16ee6ce41c0f4de179111ffca429e36ed8a2e269e94d58bff29`. The existing approval loader accepted the record against identities read from the approved export. The selected `best.keras` SHA-256 is `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b`. [Phase 8 verification](05_TEST_PLAN.md#phase-8-verification)

## Phase 9 held-out evaluation

On December 4, 2026, the owner reported 120 passing regression tests, one expected optional Phase 1 skip, and 20 warnings in 11.93 s, then authorized the first held-out run. The documented Windows CPU evaluator exited 0 for `baseline-001` epoch 12. It verified all 328 predictions, and an independent audit matched the input identities, scores, and all 12 published evidence hashes.

The frozen model scored **316/328 (96.3415%)** and **0.963545 macro F1**, missing both 0.97 floors. All recalls met 0.94 and the development-panel median and p95 were **8.4507 ms** and **9.4056 ms**. Ten of the 12 errors were Rock or Scissors predicted as Paper. The evaluated checkpoint remains `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b`.

On December 4, 2026, the owner accepted both quality shortfalls and approved Phase 9 closure with the same frozen checkpoint. TP-20 technical verification passed and both quality floors remain recorded as unmet. The closure review matched all 12 evidence hashes, the TP-19 approval, and the embedded checkpoint. Evidence is in `artifacts/model/phase9/baseline-001-epoch12/`. The SHA-256 of `completed.json` is `bbbac3bd7d8e6e2f76e23806a6733c31f1351f138b6febc593b80f8c02a0b7f2`. [TP-20](05_TEST_PLAN.md#phase-9-verification) · [Final report](10_FINAL_REPORT.md)
