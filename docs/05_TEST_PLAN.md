# Test Plan

**Project** · Rock–Paper–Scissors Image Classification using CNN  
**Status** · Phase 0 draft for human review  
**Sources** · [PRD](01_PRD.md) · [TRD](02_TRD.md) · [Dataset Design](03_DATASET_DESIGN.md) · [Implementation Plan](04_IMPLEMENTATION_PLAN.md)

## Scope, responsibilities, and environments

Verify the pipeline from source acquisition to the local CLI and Gradio demo. Review and approve this plan, [AGENTS.md](../AGENTS.md), and the [initial README](../README.md) in Phase 0 before implementation. Record technical results in this plan and approval decisions in the relevant phase record.

- **Software verification** uses Pytest for deterministic contracts, failures, boundaries, and regression checks. Use analytic arrays for tensor and metric checks and approved development images for image and model tests. Keep the ordinary test suite independent of network access and reserved test images.
- **Dataset validation** checks provenance, inventory, split integrity, and preprocessing. Combine automated checks with human review of plots, ambiguous labels, duplicate candidates, and inclusion decisions. Use the DrGFreeman release as the sole dataset.
- **Statistical model evaluation** measures predictive quality, efficiency, and generalization limits from agreed protocols. Unit checks establish that metrics are computed correctly. Model quality is assessed against approved targets at evaluation, with sample support and capture conditions reported.
- **Responsibilities and environments** · The implementer runs checks and preserves evidence. A human reviewer approves curation, phase exits, and the pre-test release gate. `L` means local VS Code, typically on CPU. `C` means Google Colab. Full epoch-based training, training-time validation, and training experiments run in Colab. Local checks include forward passes, serialization, offline validation analysis, final evaluation, and inference. `A` means automated, typically Pytest locally or an assertion-based smoke check in Colab. `M` means manual review.

## Comparison tolerances and approval gates

These are proposed starting values for specific checks. Select and record the effective value, dtype, hardware and package versions, sample IDs, justification, comparison method, and pass criterion before executing each relevant check. Compare tensors or score vectors after checking equal shapes and finite values. For predicted labels, class mappings, assignments, hashes, sample counts, and confusion counts, require exact agreement wherever identities or counts should match. An absolute tolerance below is the maximum allowed absolute elementwise difference in the stated units.

| Phase and test | Provisional tolerance or required decision | Rationale and evidence |
| --- | --- | --- |
| 1 · TP-01 | Same-environment pre/post `.keras` reload scores differ by at most `1e-6` in score units. | A float32 smoke check on a fixed small tensor allows minor numerical variation. Compare scores under the same inference settings on each runtime and record the maximum difference. |
| 1 · TP-01 portability | Colab-to-Windows CPU scores differ by at most `1e-5` per unrounded class score with exact top-class agreement. | Compare the same exported model and fixed float32 input on CPU with matched core package versions. Check the artifact hash and record the maximum absolute difference. This separate bound allows small differences across platforms. |
| 4 · TP-09 | Local and Colab deterministic tensors differ by at most `1e-5` on the normalized 0–1 scale. | Use the same development image bytes, CPU preprocessing path, and recorded contract. The bound allows small float32 rounding differences and flags meaningful decoder or transform mismatches. |
| 5–6 · TP-13 and TP-16 | Same-runtime serialization initially uses `1e-6`. Colab-to-local inference agreement initially uses `1e-5` absolute per class score using the same contract, with exact label parity. | Check unrounded scores on identical fixed development inputs. Record devices and separate serialization and cross-environment comparisons. |
| 6–7 · TP-15 and TP-17 | Independent metric implementations on identical predictions and labels agree within `1e-12` absolute in 0–1 metric units using float64 reference arithmetic. For Phase 7 local–Colab macro F1 recomputation on fixed development inputs, use the approved `1e-6` absolute bound. Investigate differences in confusion counts or in the archived reference prediction. | Metric agreement and runtime repeatability answer different questions. Record confusion counts and sample coverage alongside the metric delta. Only the single archived reference supports a per-image comparison with Colab. |
| 8 · TP-18 | Independent metrics on aligned validation scores agree within `1e-12` absolute. Windows–Colab full-validation macro F1 differs by at most `1e-6` absolute. The fixed Colab CPU validation reference and Windows CPU agree on top class with maximum absolute difference `1e-5` per unrounded class score. | The independent metric check holds scores fixed. The runtime replay checks aggregate agreement and class supports. Individual cross-runtime scores are compared on the archived reference image. |
| 8 · TP-19, then Phases 9–11 | Review the provisional quality, latency, and repeatability/parity values below using development evidence and record the approved values before test access. | Record device, sample selection, timing boundaries, and exact artifact identities. Compare top class and unrounded class scores for the same input and artifact in interface checks. |

If a check fails, preserve the result and investigate data identity, versions, ordering, transforms, and devices. A justified protocol change requires review and a documented rerun for every affected comparison. Choosing a tolerance after a failed check simply to pass it is prohibited. The Phase 8 gate requires approved numerical values and frozen model and data identities before the reserved test is opened.

## Test cases

Every case records its ID, phase, outcome (`pass`, `fail`, or `blocked`), execution command or review procedure, and evidence location. Use tolerances from the table above. Fields that depend on the dataset or final model are resolved in their owning phase.

### Setup and data readiness

| ID · Category | PRD IDs | Phase | Preconditions and inputs | Verification | Pass criterion | Where / type | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP-01 · Environment | NFR-01, NFR-02, NFR-03 · AC-04, AC-05 | 1 | Python 3.13, matched core dependencies, Jupyter kernel, fixed numeric tensor | Check interpreter/kernel identity, versions, `pip check`, and device visibility. Save/reload a small `.keras` model on each runtime. Load the hosted export locally on CPU and compare its hash, scores and top class against the reference. | Both use the recorded compatible stack. Outputs meet the respective same-runtime and cross-runtime tolerances. Report any missing GPU or dependency conflict. | L+C · A/M | Versions, devices, dependency check, artifact hash, reload and portability deltas |
| TP-02 · Prerequisite notebook execution | NFR-02 · AC-05 | 1 | Registered Python 3.13 kernel and the notebook’s default educational inputs | Run all executable cells in the [prerequisite notebook](../notebooks/00_prerequisite_learning.ipynb) in order. Check the RGB visualization, normalized values, tensor and batch shapes, and forward-pass and loss outputs. | All cells complete without errors or failed assertions. The inline RGB plot, `[0, 1]` pixel range, expected shapes, and finite forward-pass and loss outputs are present. Exercise inputs stay outside project data and evaluation. | L · A/M | Kernel identity, cell execution result, and representative outputs |
| TP-03 · Source integrity | FR-01, NFR-01 · AC-01, AC-05 | 2 | Approved archive and provenance record | Recompute SHA-256, compare to the recorded identity, inspect safe unique extraction paths, and reconcile file inventory and license record. | Correct archive matches. A missing or altered copy fails integrity and produces no accepted inventory. | L · A/M | Source metadata, count and hash report |
| TP-04 · Inventory and anomalies | FR-01, NFR-04 · AC-01 | 2–3 | Inventory and flagged or malformed inputs | Check full decode, mode, channels, size, format, path-derived labels, unique row IDs, and counts. Verify disposition for corrupt images, missing labels, unexpected files, ambiguous gestures, and published discrepancies. | Every candidate is accounted for. Eligible rows decode and carry one valid label. Exclusions have reasons and reviewed changes retain the source label and evidence. No pending disposition enters a frozen split. | L · A/M | Inventory, anomaly decisions and totals |
| TP-05 · Duplicate and session review | FR-01, FR-03, NFR-04 · AC-01 | 2–3 | File/pixel hashes, perceptual candidates, metadata | Compare SHA-256 file and decoded-pixel matches. Screen straightforward perceptual hash distances, review candidate contact sheets and conflicting labels, then audit connected groups. | Exact copies are identified, confirmed relationships share a group, disputed labels are quarantined until resolved or excluded, and unreliable session clues and residual risk are recorded. | L · A/M | Hash summary, pair and session decisions |
| TP-06 · EDA consistency | FR-02, NFR-02, NFR-04 · AC-05 | 3 | Versioned inventory, sample seed, EDA notebook | Re-run summaries and representative galleries, then verify axes, denominators and filter rules. Review class balance, dimensions, aspect ratios, channels, intensity and RGB, lighting, background, position, orientation, framing, quality, labels, and repeats. | Figures and counts reconcile to the inventory. Model-facing decisions cite permitted training evidence after freeze. Observations and uncertainty are distinguishable. | L · A/M | Notebook run, figures, inventory and decisions |
| TP-07 · Split integrity | FR-03, NFR-01, NFR-04 · AC-01 | 4 | Approved eligible rows and groups, seed, split generator | Regenerate assignments, compare canonical manifests, check one row per image, each class in each split, and no shared image IDs, file hashes, pixel hashes or groups. Inject a conflicting assignment into an audit input. | Identical regeneration and zero prohibited overlap. Intentional conflict fails. Achieved ratios and deviations are recorded, with groups taking priority. | L · A | Manifest hashes, cross-split audit and failure output |
| TP-08 · Test isolation | FR-03, FR-05, NFR-04 · AC-01, AC-02 | 4, 6, 8 | Frozen split, filtered transfer manifest and staging files | Reconcile staged paths, IDs, hashes, and classes to train/validation membership, then inspect the notebook’s actual inputs. | Test images, test per-image labels, unfiltered manifests, and the full raw archive are absent from Colab. Before split freeze, archive-wide inspection serves curation, validation, descriptive inventory, and group discovery only. | L+C · A/M | Local audit and Colab membership check |
| TP-09 · Deterministic preprocessing | FR-04, NFR-03 · AC-04 | 4 | Approved examples with representative modes, shapes and orientation | Check documented decode and RGB/orientation policy, including JPEG orientation when the decoder supports it. Verify aspect ratio, padding, resize, pixel range and dtype, and local/Colab tensor parity. Use boundaries such as dark/bright pixel values and non-square shapes. | Fixed float32 `[B,H,W,3]` tensor in `[0,1]`, expected padding, orientation and scaling once. Local/Colab differences stay within the Phase 4 bound. | L+C · A/M | Shape/range outputs and comparison deltas |
| TP-10 · Labels and batching | FR-03, FR-04 · AC-01, AC-04 | 4 | Frozen split rows, class mapping, non-divisible batch size | Verify labels against image IDs after mapping, batching, seeded training shuffle, and ordered evaluation. Reject unknown labels or incompatible mappings. | One-to-one mapping for three classes, correct alignment, final partial batch retained in evaluation, actionable mapping error. | L · A | Sample IDs, batch counts and Pytest result |
| TP-11 · Augmentation boundary | FR-04, FR-06, NFR-04 · AC-02, AC-04 | 4, 8 | Reviewed training examples, preview seed, enabled and disabled config | Repeat preview grids, inspect gesture preservation, compare disabled path to deterministic processing, and inspect validation and inference paths with augmentation enabled for training. | Reviewed previews preserve labels and fingers. Disabled baseline and evaluation or inference inputs remain deterministic. Random transforms reach training only. | L · A/M | Preview grids, seed and regression outputs |

### Model, experiments, and release

| ID · Category | PRD IDs | Phase | Preconditions and inputs | Verification | Pass criterion | Where / type | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP-12 · CNN contract | FR-04, FR-05, NFR-02 · AC-02, AC-05 | 5 | Approved input shape, CNN design and training labels | Inspect layer shapes and parameter counts. Check batch sizes one and greater than one, finite scores and loss, three outputs, and softmax sums within a declared numerical bound. | Count and dimensions match approved design. The output and loss accept the recorded sparse-label contract, and invalid shapes fail clearly. | L · A/M | Model summary and forward-pass results |
| TP-13 · Serializability | FR-05, FR-07, NFR-03 · AC-04 | 5 | Fixed development inputs and untrained baseline | Compare model signatures, forward-pass scores, and labels before and after `.keras` save/load. | Same signatures and labels with finite scores inside the stated phase tolerance. | L · A | Reload evidence and score deltas |
| TP-14 · Training and recovery | FR-05, FR-07, NFR-01 · AC-02, AC-05 | 6 | Baseline settings, approved staging, registered checkpoint rule | Track finite losses, expected train/validation coverage, and per-epoch rows. Compare the selected checkpoint with the history. Simulate or review an interrupted run and verify recovery metadata. | Each completed epoch has aligned metrics. Full-validation macro F1 and the predeclared tie rule select the checkpoint. Interrupted attempts stay identifiable and resume only from verified state, or restart with a recorded new run ID. | C · A/M | CSV, checkpoint and recovery record |
| TP-15 · Metric correctness | FR-05, FR-06, FR-08 · AC-02, AC-03 | 6–7 | Hand-checkable labels and scores partitioned into unequal batches, including a partial last batch and a class with zero predicted positives | Compare implementation to an independent calculation from the complete labeled prediction set. Verify accuracy, precision, recall, support, per-class and macro F1, confusion axis order, and explicit zero-division handling. Reorder batches without changing sample pairings. | Whole-split result matches the independent reference and is invariant to batch partitioning. No batch-level F1 averaging. Detect mismatched counts or alignment and preserve fixed class order. | L+C · A | Reference counts, metric comparison and Pytest result |
| TP-16 · Export and portability | FR-07, NFR-01, NFR-03 · AC-04, AC-05 | 6, 8 | Colab `.keras` export and development examples | Verify file hashes, class mapping, contract, configs, history, source/data/runtime identities, and local CPU reload. Compare scores on matched inputs and check a missing or altered bundle component. | Bundle is complete and reload agrees within the phase tolerance. Incomplete or incompatible bundles fail with a clear reason. | L+C · A/M | Bundle manifest, local run log and parity deltas |
| TP-17 · Validation diagnosis | FR-05, FR-06, NFR-04 · AC-02, AC-05 | 7 | Baseline checkpoint, validation manifest and history | Recompute metrics locally. Independently calculate macro F1 from all aligned validation predictions and labels. Reconcile counts and class order, compare the local result to the recorded Colab metric, and review curves, representative errors and shortcut hypotheses. | The reference and implementation agree under the Phase 7 bounds. The report identifies the checkpoint, accounts for the complete validation split, and documents evidence and limits for the planned experiments. | L · A/M | Validation report, reference and runtime deltas, hypotheses |
| TP-18 · Experiment controls | FR-06, FR-07, NFR-01, NFR-04 · AC-02, AC-05 | 8 | Baseline, candidate run records, frozen probe evidence and prespecified protocol | Compare split identities, actual configurations, declared factor and fixed controls, sample coverage and metric definitions. Verify local CPU reload and replay. Reproduce validation-based selection with the declared tie rule and review every attempt. | Baseline and at least one comparable candidate are auditable. Selection uses full-validation macro F1. Deviations and failed or neutral runs remain visible. | L+C · A/M | Input audits, logs, histories, probe and resource evidence, provisional selection |
| TP-19 · Pre-test sign-off | FR-06, FR-08, NFR-03, NFR-04 · AC-02, AC-03, AC-04 | 8 | Development performance and benchmark evidence, selected bundle and split | Freeze model hash, mapping, preprocessing and split. Review signed target, latency and repeatability/parity protocol. Confirm reserve isolation and exercise a missing-approval check. | Approval and concrete values predate test access. Absent approval or identity mismatch blocks the final evaluation. | L · A/M | Approved gate, thresholds and artifact identities |
| TP-20 · Held-out evaluation | FR-08, NFR-03, NFR-04 · AC-03, AC-05 | 9 | Approved TP-19 gate and local reserved test set | Run frozen evaluation and reconcile all predictions and supports. Report accuracy, macro precision, macro recall, macro F1, per-class precision, recall, F1 and support, a confusion matrix, learning curves, test errors, parameters, `.keras` bytes, and end-to-end prediction latency under the frozen protocol. | Complete, reproducible report with target outcomes, labeled axes, benchmark conditions, and qualified claims. Any quality miss is recorded and reviewed without retuning on test results. | L · A/M | Metrics, report, figures and timing record |
| TP-21 · Inference parity | FR-04, FR-09, FR-10, NFR-03 · AC-04 | 10 | Evaluated bundle and fixed supported development examples | Send the same PNG, `.jpg`, and `.jpeg` files through both surfaces and compare the shared predictor’s unrounded result before presentation rounding. Include EXIF-rotated JPEG and check score-to-label mapping. | Both surfaces decode supported files consistently, return the same top label and a finite score in `[0,1]`, and match within the approved Phase 8 parity tolerance. | L · A/M | Pytest results, UI smoke notes and deltas |
| TP-22 · Inference failures | FR-09, FR-10, NFR-03 · AC-04 | 10 | Documented image limits and valid/missing/incompatible bundle inputs | Exercise unreadable or corrupt content, unsupported formats, missing paths, a documented size boundary and over-limit input, and absent or incompatible models. | Boundary-sized supported input works and over-limit input is rejected. CLI exits nonzero for errors and the UI gives actionable feedback. No partial prediction is shown. | L · A/M | Error output and UI smoke notes |
| TP-23 · Integration and replay | FR-01, FR-07, FR-08, FR-09, FR-10, NFR-01, NFR-02, NFR-03, NFR-04 · AC-01, AC-02, AC-03, AC-04, AC-05 | 11 | Approved deliverables and clean supported environment | Follow the README, run relevant Pytest and entry-point checks, reconstruct a run from its recorded inputs, and replay local bundle/inference checks. Review requirement traceability. | Exact revision, dataset and split, config, and artifact can be located. Local checks reproduce documented evidence, all acceptance outcomes are recorded, and the repository handoff is reviewable. | L · A/M | Commands, results, run reconstruction and signed checklist |

## Execution order, regression, and phase exits

From Phase 4 onward, the project owner executes verification using the commands, inputs, environments, and expected outputs documented by Codex. Explicit authorization is required for Codex to execute a check. Record outcomes and draw conclusions after the owner supplies actual execution results. Keep checks without execution evidence pending. [User-executed workflow](../AGENTS.md#user-executed-workflow-from-phase-4-onward)

1. Run environment checks and verify Phase 1 notebook execution. Verify acquisition and inventory before EDA, and approve anomaly and grouping decisions before split freeze.
2. Audit split isolation and preprocessing before the model smoke checks. Run metric-reference checks before trusting training metrics. Reverify staging every time data moves to Colab.
3. Review baseline and experiment evidence, then pass the mandatory Phase 8 release gate before Phase 9 test access. Finish the inference and clean-environment checks in Phases 10–11.

Run focused Pytest checks after changes and rerun affected downstream checks after a change to data, transforms, model, or dependencies. A failed prerequisite blocks dependent checks. Record command, actual result, affected IDs, and next action, then preserve failed run records. Add a regression check for a defect when it can be reproduced without the reserve. Changes to frozen splits or artifacts require a reviewed new identity and comparable reruns as applicable. A phase exits when its evidence is present, failures are resolved or explicitly dispositioned within the approved requirements, and the human reviewer approves progression. After final evaluation, any test-informed changes require a reviewed evaluation plan before another held-out claim.

## Requirement-to-test traceability

The cases below supply verification evidence for the original [PRD acceptance criteria](01_PRD.md#10-success-and-acceptance-criteria) and the [TRD mapping](02_TRD.md#22-prd-to-trd-requirement-traceability).

| ID | Primary tests |
| --- | --- |
| FR-01 | TP-03, TP-04, TP-05, TP-23 |
| FR-02 | TP-06 |
| FR-03 | TP-05, TP-07, TP-08, TP-10 |
| FR-04 | TP-09, TP-10, TP-11, TP-12, TP-21 |
| FR-05 | TP-08, TP-12, TP-13, TP-14, TP-15, TP-17 |
| FR-06 | TP-11, TP-15, TP-17, TP-18, TP-19 |
| FR-07 | TP-13, TP-14, TP-16, TP-18, TP-23 |
| FR-08 | TP-15, TP-19, TP-20, TP-23 |
| FR-09 | TP-21, TP-22, TP-23 |
| FR-10 | TP-21, TP-22, TP-23 |
| NFR-01 | TP-01, TP-03, TP-07, TP-14, TP-16, TP-18, TP-23 |
| NFR-02 | TP-01, TP-02, TP-06, TP-12, TP-23 |
| NFR-03 | TP-01, TP-09, TP-13, TP-16, TP-19, TP-20, TP-21, TP-22, TP-23 |
| NFR-04 | TP-04, TP-05, TP-06, TP-07, TP-08, TP-11, TP-17, TP-18, TP-19, TP-20, TP-23 |
| AC-01 | TP-03, TP-04, TP-05, TP-07, TP-08, TP-10, TP-23 |
| AC-02 | TP-08, TP-11, TP-12, TP-14, TP-15, TP-17, TP-18, TP-19, TP-23 |
| AC-03 | TP-15, TP-19, TP-20, TP-23 |
| AC-04 | TP-01, TP-09, TP-10, TP-11, TP-13, TP-16, TP-19, TP-21, TP-22, TP-23 |
| AC-05 | TP-01, TP-02, TP-03, TP-06, TP-12, TP-14, TP-16, TP-17, TP-18, TP-20, TP-23 |

## Phase 1 execution evidence

**Phase 1 closed** · TP-01 passed on Windows and hosted Colab, including Colab-to-Windows portability. Existing execution evidence meets TP-02. The project owner explicitly approved Phase 1 closure and authorized Phase 2 implementation.

The original Python 3.11.9 setup passed local verification before the approved move to Python 3.13. Its `.venv` and `rps-cnn` kernel are retained for rollback. Git 2.51.0 initialized the project root with zero commits. The ignore checks covered local environments, raw data, manifests, models, notebook checkpoints, caches, and credential filenames.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-01 · Local environment | Passed | Reused Python 3.13.3 on Windows x64. Verified the `rps-cnn-313` kernel points to `.venv313\Scripts\python.exe`. TensorFlow 2.21.0 loaded Keras 3.13.2 and NumPy 2.4.6. TensorFlow listed `CPU:0` and no GPU. `pip check` exited 0 with no broken requirements. |
| TP-01 · Local serialization and portability test | Passed locally | The fixed float32 input `[[1.0, 2.0]]` had a maximum absolute `.keras` round-trip difference of `0.0`. All three Pytest cases passed with files from a local execution of the Colab notebook. The portability test’s local rehearsal also had a maximum absolute difference of `0.0`. |
| TP-01 · Hosted Colab | Passed (user-reported) | Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, and NumPy 2.4.6. Jedi 0.20.1 installed successfully as a Colab runtime-specific dependency fix outside the project requirements. Hosted `pip check` reported `No broken requirements found.` Matrix multiplication returned `[[11.]]` on `/job:localhost/replica:0/task:0/device:GPU:0`, confirming GPU execution. The same-runtime `.keras` reload yielded a maximum absolute score difference of `0.0`. |
| TP-01 · Colab-to-Windows transfer | Passed | The downloaded `.keras` model matched reference SHA-256 `3e9637e5e52b151614b39c989f90fe1ff0d5fd6af79a0a3b9778e3203ab94890`. Both files were copied and verified under `artifacts/phase1/colab/`. In `.venv313`, `pytest -q -s -k colab_export` returned **1 passed, 2 deselected**. The test confirmed matching core versions, top-class index `1` on both CPUs, and a maximum absolute score difference of `1.49011612e-08` against the `1e-5` limit. |
| TP-02 · Prerequisite notebook execution | Passed | The registered `rps-cnn-313` kernel ran all four code cells and produced an inline PNG. The swatch decoded to `(2, 3, 3)`, formed a `(1, 2, 3, 3)` batch, and spanned `[0, 1]` after scaling. The fixed logits were `[-0.5, 0.75]` and the label-1 loss was approximately `0.251929`. |

## Phase 2 execution evidence

**Phase 2 closed** · The project owner approved closure based on the acquisition, inventory, and exact-duplicate evidence. The owner accepted the measured counts and the published-count discrepancy while preserving the original source labels. The [Phase 3 evidence](#phase-3-execution-evidence) tracks the follow-up visual, perceptual, and capture-session checks.

| Check | Status | Evidence |
| --- | --- | --- |
| TP-03 · Source integrity | Passed | The approved Downloads ZIP was `archive (4).zip`, 320,716,788 bytes. Its SHA-256 is `3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508`. The raw copy matched the original. Preflight validated member names and extraction paths, and the rerun rechecked every extracted file against the preserved ZIP. The ZIP’s two identical README copies record CC BY-SA 4.0. The provenance JSON records the local file timestamp, archive fingerprint, and source attribution. The Kaggle release identifier and exact retrieval date were unavailable. |
| TP-04 · Inventory and anomalies | Phase 2 passed | All 4,376 PNG entries were inventoried before curation and decoded as RGB, 300 × 200 pixels, with labels derived from the original class folders. Nine visual spot checks, three per class, matched their labels. Two README entries were counted separately. There were 2,188 eligible rows, 2,188 exact-copy exclusions, and zero pending rows. There were no decode, format, dimension, or source-label anomalies. |
| TP-05 · Exact duplicates and lineage | Phase 2 passed | Each of the 2,188 same-path pairs matched both its file and decoded-pixel SHA-256. Both hash comparisons found 2,188 cross-tree duplicate groups and zero within-tree duplicate groups. An independent audit confirmed one eligible representative per group selected by ordinal path order, unchanged labels, and complete links from every copy. Perceptual and session checks remain scheduled for Phase 3. |

| Count source | Rock | Paper | Scissors | Total |
| --- | ---: | ---: | ---: | ---: |
| Bundled README | 726 | 710 | 752 | 2,188 |
| Creator’s project overview | 710 | 726 | 752 | 2,188 |
| Observed entries per tree | 726 | 712 | 750 | 2,188 |
| Eligible inventory | 726 | 712 | 750 | 2,188 |

The accepted inventory has two more Paper and two fewer Scissors images than the bundled README. The creator’s overview also differs on Rock and Paper. The eligible inventory retains the ZIP’s original folder labels and duplicate lineage. The archive fingerprint identifies the measured dataset, and the differing published counts remain documented as provenance discrepancies. [Creator’s dataset overview](https://github.com/DrGFreeman/rps-cv-data-science#dataset)

The full `.venv313` suite reported **21 passed** with two existing Keras deprecation warnings from the Phase 1 serialization test. A second run on the approved ZIP produced byte-identical provenance, inventory, and validation files. The inventory SHA-256 is `3ce3874c12e586aa4d29677be44e6a16155cbde82713ed980c8a0ed1acd1ff50`.

Local evidence includes the [provenance JSON](../data/manifests/3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508/provenance.json), [inventory CSV](../data/manifests/3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508/inventory.csv), [validation report](../artifacts/data/3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508/validation.json), and [label spot-check](../artifacts/data/3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508/label-spot-check.png). Git ignores these directories.

## Phase 3 execution evidence

**Phase 3 closed** · The project owner approved a limited visual review and authorized closure once the revised checks passed. TP-04, TP-05, and TP-06 passed under the approved review policy. Phase 4 awaits separate approval. The approved archive and Phase 2 inventory hashes above identify the inputs.

The owner reviewed 36 of 75 image cases and 40 of 128 pair cases. The recorded pair decisions are 19 confirmed near duplicates, 12 conservative co-groupings, and 9 distinct pairs, including all 8 cross-label cases. Under the approved waiver, 88 unreviewed same-label candidates receive conservative links. The other 39 image cases retain their source labels and eligibility based on available evidence. Their visual review fields remain blank. The grouping snapshot records the coverage and policy categories separately.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-04 · Inventory and anomalies | Passed under the approved review policy | All 4,376 RGB PNG rows reconcile. The finalized inventory retains 726 Rock, 712 Paper, and 750 Scissors representatives. It retains the 2,188 exact-copy exclusions and has zero pending rows, new exclusions, or label corrections. The 13 restored IDs match the previous quarantine and the endpoints of the distinct cross-label pairs. |
| TP-05 · Duplicates and sessions | Passed under the approved grouping policy | Screened 2,392,578 unordered representative pairs. An independent graph traversal verified 2,087 components covering every row, including 2,188 exact-copy and 119 non-exact links. It found no mixed-label groups and no distinct pair endpoints sharing a component. Group support was 669 Rock, 684 Paper, and 734 Scissors. No trusted session links were found. |
| TP-06 · EDA consistency | Passed | Two fresh `.venv313` kernels each ran all 16 cells after the policy change. The 46 compared outputs were byte-identical, including 35 figures and contact sheets, the final inventory, group map, and review snapshot. Class totals reconcile with the inventory. The figures use decoded entries for geometry, eligible images for per-image statistics, eligible class pixels for intensity histograms, and all unordered eligible pairs for the distance histogram. |

**Measured findings.** The per-image mean brightness proxy ranged from 77.37 to 167.40 on the 0–255 scale. Median image brightness for Rock, Paper, and Scissors was 119.20, 119.63, and 118.06. With a 10-pixel border, the respective median shares of pixels where green exceeded red and blue were 91.69%, 91.03%, and 90.81%. The three distributions share a predominantly green border. The class medians alone give limited evidence about class-associated cues.

**Screening and calibration.** Distance bins 0–5 contained 6, 28, 85, 197, 402, and 766 pairs. A provisional radius of 2 yields 119 cases, about 0.005% of all pairs. The next bin adds 197. The review includes eight additional cross-label pairs at distances 3–4 and one visually similar same-label boundary example (D08). The 127 primary cases are paged eight per sheet, and D08 appears on a calibration sheet with its own review row.

The owner confirmed `P001`, `P003–P007`, `P011`, `P014`, `P016–P021`, `P024`, `P113`, `P115`, `P117`, and `D08`. The owner approved conservative co-grouping for `P002`, `P008–P010`, `P012`, `P013`, `P015`, `P022`, `P023`, `P114`, `P118`, and `P119`. The distinct decisions cover `P116` and `P120–P127`. The retained gallery IDs are `I001–I012`, `I022–I033`, and `I043–I054`.

The final component sizes by eligible representative count are 2,018 singletons, 50 pairs, 13 triples, 3 groups of 4, 2 groups of 6, and 1 group of 7.

**Pilot visual observations.** D02 has an equal dHash despite different wrist cuff visibility and framing. D07 at distance 3 shows a fist and an open hand. D08 at the same distance shows similar finger placement and framing in two Paper images and was confirmed by the owner. The eight distinct priority pairs P120–P127 visibly differ in finger extension, despite broadly similar framing. In the image review, the sleeve covers much of the hand in I013, I019 appears blurred, and I022 shows wrist pixels in the right border. The dark tail includes black sleeves, so its brightness statistic reflects scene content as well as illumination.

**Capture-session limits.** All image filenames have 16-character alphanumeric stems. PNG metadata in the 2,188 representatives contained DPI in two images and zero EXIF tags. ZIP member timestamps clustered on a single date within 38 seconds and have no corroborated capture meaning. Session-based grouping therefore has no trusted links. The uniform setup, partial visual coverage, and limited recall of dHash leave residual leakage risk. Conservative links can also merge distinct captures, which can constrain allocation.

**Phase 4 questions.** Use training examples after split freeze to inspect aspect-ratio preservation and padding, scaling of the stored RGB range, and whether geometric or brightness previews preserve gesture and finger visibility. The border observations motivate a possible validation sensitivity check once a baseline exists. Group-aware allocation will use the reviewed components and eligible per-class counts.

**Local evidence.** The `phase3-v1` subdirectory beneath the archive ID contains `summary.json` and PNGs under `artifacts/data/`. The corresponding directory under `data/manifests/` contains the review CSVs, `review-policy.json`, session evidence, and the versioned inventory, group map, and review snapshot. The summary records their filenames, hashes, runtime, source file hashes, and seed. The approved version is `1581e3886723a83ad16eac09dcaeeeab39e3e6ab104a1bb46ee023192d700748`. [Execution and review instructions](../README.md#phase-3-exploratory-data-analysis)

The full Windows `.venv313` suite returned **28 passed, 1 skipped** with two existing Keras deprecation warnings. The skipped Colab transfer check requires its Phase 1 artifact environment variable and has separate recorded evidence above. Eight Phase 3 tests include a regression for the waiver, transitive quarantine, restored eligibility, and preserving unreviewed case evidence.

The independent rerun audit matched all 4,376 image IDs, source labels, representative IDs, and component links to the Phase 2 lineage. The raw archive, inventory, provenance and Phase 2 validation report hashes matched before and after the run.

## Phase 4 execution evidence

**Phase 4 closed** · TP-07 through TP-11 met the acceptance criteria. The owner supplied the execution results and approved closure conditional on evidence validation. Read-only review reconciled the local evidence with the owner's results. Phase 5 awaits separate approval.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-07 · Split integrity | Passed | The frozen manifest matched the audit and the owner-reported regeneration checksum. All 2,188 eligible rows matched the approved inventory exactly once, and every split contains each class. Independent checks found zero overlap by image ID, group, file SHA-256, or decoded-pixel SHA-256. The owner-run tests passed the intentional-conflict rejection cases. |
| TP-08 · Test isolation | Passed | The ZIP and filtered manifest matched their saved hashes. All 1,860 staged image names and byte hashes and their manifest rows matched the frozen train and validation assignments. Archive membership excluded test images, test label rows, and unfiltered manifests. The saved Colab report confirmed the same archive, split, contract, and counts. |
| TP-09 · Deterministic preprocessing | Passed | Owner-run decoder tests covered PNG, JPEG EXIF orientation, RGB conversion, resizing, padding, and scaling. The approved contract produces 96 × 144 × 3 RGB float32 tensors in `[0,1]` with aspect-ratio-preserving bilinear sizing, centered padding at 128 before normalization, and division by 255 once. The hosted CPU report matched the shape and dtype and recorded a maximum absolute difference of **0.0** against `1e-5` for the fixed training reference. |
| TP-10 · Labels and batching | Passed | The frozen mapping is `rock=0`, `paper=1`, `scissors=2`. Owner-run tests covered image-to-label alignment, repeatable seeded shuffle, stable validation order, rejection of incompatible mappings, and retention of the final partial batch. |
| TP-11 · Augmentation boundary | Passed | The owner reviewed and approved the training grids. Both grid hashes and all six preview rows matched the approval record and frozen training assignments. Owner-run tests covered seeded replay, unchanged output with augmentation disabled, and rejection of validation augmentation. The baseline defaults to augmentation off. The approved optional settings are ±5° rotation, ±4% translation, ±5% zoom, and ±0.04 brightness on the normalized scale, with horizontal flip disabled. |

| Split | Rock | Paper | Scissors | Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 508 | 498 | 525 | 1,531 | 69.9726% |
| Validation | 109 | 107 | 113 | 329 | 15.0366% |
| Test | 109 | 107 | 112 | 328 | 14.9909% |

Seed `42` produced the frozen split version `b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb`, with manifest SHA-256 `e0d83c574e797be7f714c095cfe209816a98708ccab670f429b83d21697abb10`. The approved contract SHA-256 is `d8a84720ee9d18bef96fafee413d0b2918270d006a5c23ee239c1e0aa74b11fa`. The local evidence directory under `artifacts/data/phase4/<split-version>/` holds the split audit and freeze record, the approved preview and contract, and the staging audit, ZIP and `colab-verification.json` under `staging/`. The full assignment CSV stays local. [Phase 4 execution steps](../README.md#phase-4-owner-execution)

The first owner-run suite reported 13 passed, 8 Windows path-length setup errors, and 802 warnings. After the file I/O and AutoGraph changes, the Phase 4 suite reported **22 passed in 24.21 s** and the inventory and EDA regression suite reported **26 passed in 8.13 s**. The owner reported Colab exit code 0. The initial upload checksum mismatch cleared after the upload finished. Installing the already-pinned Pillow 13.0.0 resolved the hosted version mismatch. The successful report records Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, and Pillow 13.0.0.

**Limits.** Capture-session identity remains unknown, so the group and hash audits leave residual capture-related leakage risk. Cross-runtime parity covers one training image on CPU. The reserved test images remain local for the approved final evaluation.

## Phase 5 execution evidence

**Phase 5 closed** · TP-12 and TP-13 met the acceptance criteria. The owner supplied the execution results and approved closure conditional on evidence validation. Phase 6 awaits separate approval.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-12 · CNN contract | Passed | The saved summary matched the approved layer sequence, shapes, and 176,859 trainable parameters. The CPU smoke report recorded float32 signatures `[B,96,144,3]` and `[B,3]`, seed-42 initialization repeatability, finite probabilities summing to 1.00000006 within `1e-6`, and finite sparse loss of 1.0518961. The split, preprocessing contract, archive, and training-reference identities matched Phase 4. The owner-run tests additionally covered batches of 1 and 3 and rejection of invalid shapes or mappings. |
| TP-13 · Serializability | Passed | The saved CPU smoke report records unchanged signatures and top-class index 2 and a maximum absolute reload difference of **0.0** against `1e-6`. The local `untrained.keras` SHA-256 matched `smoke.json` and the archive configuration shows the approved layer sequence. |

The owner-run `pytest tests/test_model.py -q` reported **6 passed in 32.93 s** with 10 non-blocking Keras/NumPy deprecation warnings. The saved evidence is in `artifacts/model/phase5/`. The `untrained.keras` SHA-256 is `1a0ecc9b4ec83ae8abf895c8a07bea03d4b55ebd4bc719e86dbd093fc84924cc`. The smoke used Python 3.13.3, TensorFlow 2.21.0, Keras 3.13.2, and NumPy 2.4.6 on local CPU. The parity evidence covers one fixed training reference in the same runtime. [Owner execution](../README.md#phase-5-owner-execution)

## Phase 6 execution evidence

**Phase 6 closed** · The Phase 6 portions of TP-08 and TP-14–TP-16 met their acceptance criteria. The owner supplied execution results and approved closure conditional on evidence validation.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-08 · Test isolation | Passed | The owner reported successful Colab preflight. The input audit, source archive, verified Phase 4 staging archive, and exported run metadata matched by checksum. The filtered manifest covered 1,531 training and 329 validation rows. The export contains one validation PNG for parity, verified against its staged row and byte hash. |
| TP-14 · Training and recovery | Passed | Tesla T4 completed all 15 epochs with finite loss and accuracy, full coverage, and 48 optimizer updates per epoch for 720 total. History, epoch records, learning curves, and checkpoint hashes agree. Exact ranking selected epoch 12. The recovery log records a fresh run. Owner-run fixture tests exercised an uncommitted epoch, checkpoint restoration, and rejection of incorrect weights, optimizer state, and hashes. |
| TP-15 · Metric correctness | Passed | Owner-run tests passed the independent metric and batch-invariance checks, including unequal batches and a class with zero predicted positives. Read-only review recomputed accuracy and whole-validation macro F1 from all 15 saved confusion matrices and matched the reported values within `1e-12`. The class supports were 109 Rock, 107 Paper, and 113 Scissors each epoch. |
| TP-16 · Export and portability | Passed | The export ZIP and every payload matched their recorded SHA-256. The local CPU report matched the frozen identities and trained checkpoint, reported exact top-class agreement (Paper, index 1), and recorded a maximum absolute difference of **1.1920928955078125e-07** against `1e-5`. The difference was independently recalculated from the saved scores. Owner-run tests covered incomplete and altered bundle rejection. |

The owner ran `pytest tests/test_train.py tests/test_evaluate.py tests/test_artifacts.py -q` with **28 passed in 23.25 s** and eight non-blocking Keras/NumPy deprecation warnings. The owner resolved the hosted Pillow kernel mismatch and Drive authentication issue. Colab used Python 3.13.16 and Windows used 3.13.3. Both recorded TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, Pillow 13.0.0, and Matplotlib 3.11.2.

The archive and model identities and run metrics are recorded in the experiment log. The validation results describe the frozen development split and its capture conditions. Capture-session identity is unknown. Recovery evidence comes from fixtures, and the CPU parity result covers one fixed validation image. The held-out test evaluation remains gated. [Experiment log](08_EXPERIMENT_LOG.md#phase-6-baseline) · [Owner execution](../README.md#phase-6-owner-execution)

## Phase 7 verification

**Phase 7 closed** · TP-17 passed. The owner ran the initial replay, authorized AI-assisted visual review and local execution for the remaining checks, and explicitly approved closure on December 1, 2026. A read-only check of the local Phase 6 export matched its recorded ZIP SHA-256 and computed `08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b` directly from its `best.keras` member.

The local staged ZIP matched SHA-256 `8444345adb899708b13a05d0095cc4c8364abf3c479a8990b9fdc53f53f2b4d9`. Its manifest and contract identities and the fixed validation reference matched the export. The staged assignments contained 1,531 training and 329 validation rows, with validation support of 109 Rock, 107 Paper, and 113 Scissors. These checks read archive metadata and checksums without extracting artifacts or scoring images.

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-17 · Validation diagnosis | Passed | The Windows CPU replay covered 329 validation images in frozen manifest order across 11 batches, including a last batch of nine. Accuracy was 325/329 and macro F1 was 0.9878040869652303. Independent metric delta was 0.0 within `1e-12`. The Colab macro F1 delta was 0.0 within `1e-6` and the aggregate confusion matrix matched. The single archived reference remained Paper and differed in score by at most `1.1920928955078125e-07` against `1e-5`. The report reviews epoch curves and all four replay errors. |
| TP-17 · Paired diagnostic review | Passed | AI-assisted visual review covered all 108 pairs. The 10 exclusions comprised three variants of one blurred original, five masks covering gesture pixels, and two shifts that clipped the hand. The first freeze correctly rejected a mismatched supplied digest. After the stored plan and all three preview hashes were verified, the notebook used the matching plan digest and froze the review at SHA-256 `8ef47267d1b6aca744b038677539ad7ad67b972358bde1e33fc83fb58698a031` before scoring 98 eligible pairs. An independent audit recalculated the paired score changes and group counts from the saved CSV. |

The confusion matrix was `[[109, 0, 0], [2, 105, 0], [1, 1, 111]]` with true rows and predicted columns in Rock, Paper, Scissors order. The border mask changed 19 of 30 eligible predictions, with a mean true-class score change of −0.616285. Neither six-pixel shift changed a predicted label across 34 eligible pairs per direction. The left and right shifts averaged −0.023638 and +0.000881, respectively. [Experiment log](08_EXPERIMENT_LOG.md#phase-7-validation-replay)

The `.venv313` suite `pytest tests/test_evaluate.py tests/test_artifacts.py tests/test_validation_analysis.py -q` returned **30 passed in 33.87 s**, exit code 0. Evidence is in `artifacts/model/phase6/validation/baseline-001/`, including `tp17-pytest.txt`, `diagnostics-review.csv`, `diagnostics-frozen.json`, `diagnostics.csv`, `diagnostics-summary.json`, and `validation-report.md`. The original replay report is preserved as `validation-report.replay.md`.

The diagnostic sample is small and drawn from the frozen validation set. Capture-session identity remains unknown, eligibility differs by variant, and scores are uncalibrated. The mask changes both border content and the transition into the bands. The measured sensitivity applies to that combined change on eligible pairs. Individual cross-runtime prediction agreement was checked on the one archived reference. The reserved test split remains gated. [Owner execution](../README.md#phase-7-owner-execution) · [Diagnostic protocol](07_EXPERIMENT_PLAN.md#phase-7-validation-diagnostics)

## Phase 8 verification

**Phase 8 closed** · TP-18 and TP-19 passed on December 4, 2026. The owner approved the audited selection of `baseline-001` epoch 12 and the evaluation protocol. The existing approval loader verified the published record against the reviewed selection and frozen export. Reserve access requires separate authorization. [Experiment log](08_EXPERIMENT_LOG.md#phase-8-registered-attempts) · [Experiment protocol](07_EXPERIMENT_PLAN.md#phase-8-controlled-comparisons)

| Check | Status | Observed evidence |
| --- | --- | --- |
| TP-18 · Local checks and source preparation | Met | `.venv313` Pytest exited 0 with **101 passed, 1 skipped, 20 warnings** in 42.31 s. The skipped Phase 1 check requires `RPS_COLAB_SMOKE_DIR`. Verified both source ZIPs against their audits, both Colab exports against supplied SHA-256 digests, frozen split and contract identities, and the translation preview approval covering 24 variants. |
| TP-18 · Paired border diagnostic | Met | Verified the frozen review of 30 cases, including a 28-case hard/gradual intersection. Independently confirmed the same 126 ordered probe pairs for all three models: 30 hard masks, 28 gradual masks and 34 shifts in each direction. |
| TP-18 · Colab execution and local comparison | Met | Both candidates completed 15 epochs on Tesla T4 at 48 optimizer steps per epoch with pinned packages. Both passed local CPU reference parity and whole-validation reconciliation. The comparison recorded the 1,531 clean training and 329 validation samples, histories, gaps, class and probe metrics, bytes and CPU timings. All three confusion matrices matched their archived Colab records. The verified six-decimal ranking was `baseline-001` (0.987804), `translate-001` (0.987653), then `gap-001` (0.941938). |
| TP-19 · Pre-test approval | Passed | The selected model achieved 325/329 validation accuracy, 0.987804087 macro F1 and minimum class recall of 0.981308. Median and p95 CPU latency were 26.20 ms and 34.14 ms. Repeated local class scores were identical across all three passes. Missing-approval and identity-mismatch fixture tests passed. The owner approved the model and thresholds below. The published record matched the reviewed selection, checkpoint, split, class mapping and contract. The development manifest contains only train and validation assignments. |

Evidence is under `artifacts/model/phase8/comparison/`. The reviewed `selection.json` SHA-256 is `0c9c0daa98a1aa348a05fa3bbc937d548f01ef2a7a7e05e634779baf84b5594c`. The published `artifacts/model/phase8/pretest-approval.json` SHA-256 is `2cd6e87ba666e16ee6ce41c0f4de179111ffca429e36ed8a2e269e94d58bff29`. The test transcript is `artifacts/model/phase8/local-pytest-2026-12-04.txt`.

### Approved TP-19 values

| Measure | Approved target or tolerance | Measurement scope |
| --- | --- | --- |
| Classification quality | Accuracy and macro F1 each `≥ 0.97`. Recall for each class `≥ 0.94`. | Apply these floors to the full frozen test split during the separately authorized Phase 9 evaluation. |
| End-to-end CPU latency | Median `≤ 50 ms` and nearest-rank p95 `≤ 100 ms` on Intel Core i5-1335U. | Use one image per call, from reading bytes through decoding, preprocessing, inference, and extraction of the class and unrounded scores. Load the model before timing. Use 10 warm-ups and 3 passes of the same 30 development PNGs, the first 10 frozen validation IDs per class in sorted order, for 90 timed calls. Record CPU and runtime. |
| Independent metrics and cross-runtime replay | `≤ 1e-12` absolute for independent metrics on the same aligned labels and predictions. `≤ 1e-6` absolute macro F1 for Windows–Colab full-validation replay. | Check supports and confusion counts and record deviations from the same checkpoint on the same manifest. |
| Cross-runtime reference | Exact predicted class and `≤ 1e-5` maximum absolute difference between corresponding unrounded class scores. | Compare local CPU scores with the archived Colab CPU reference for the same PNG, model and preprocessing. |
| Same-runtime repeatability and interface parity | Exact top class and `≤ 1e-6` maximum absolute difference between corresponding unrounded class scores. | Compare identical image bytes with the same artifact, mapping and shared predictor before display rounding. Include PNG, JPG, JPEG and EXIF orientation in interface verification. |

Development evidence supported these values at sign-off. Phase 9 evaluates held-out performance and Phase 10 verifies interface parity. [Experiment log](08_EXPERIMENT_LOG.md#phase-8-registered-attempts)

## Phase 9 verification

**Phase 9 closed · TP-20 technical verification passed.** On December 4, 2026, the owner accepted the held-out evidence and approved closure with two unmet quality targets. The authorized Windows CPU run exited 0 and reported `verification_status: passed` and `targets_passed: false`. Accuracy and macro F1 remain below their approved 0.97 floors. [Owner execution guide](../README.md#phase-9-owner-execution) · [Final report](10_FINAL_REPORT.md)

The owner reported **120 passed, 1 skipped, 20 warnings in 11.93 s**, with zero failures. The suite's sole skip condition is the optional Phase 1 hosted artifact reload when `RPS_COLAB_SMOKE_DIR` is unset, as prescribed for the Phase 9 regression run.

| TP-20 check | Status | Verified evidence |
| --- | --- | --- |
| Gate and input integrity | Passed | The pinned TP-19 approval and selection, export, epoch-12 checkpoint, archive, split, contract, preprocessing source, and class mapping matched. Approval preceded reserve access. The independent audit matched all 328 image hashes and the approved development stage hash. |
| Coverage and metric reconciliation | Passed | All 328 unique predictions matched the test manifest in order, with supports 109 Rock, 107 Paper, and 112 Scissors. Confusion counts and supports matched exactly. The largest independent metric delta was `1.1102230246251565e-16` against `1e-12`. |
| Accuracy and macro F1 | Missed both floors | Accuracy was **316/328 (96.3415%)** and macro F1 **0.963545**. Both floors were 0.97. |
| Class recall | Passed | Rock **95.4128%**, Paper **98.1308%**, Scissors **95.5357%** against 94% for each. |
| Latency and repeatability | Passed | The panel matched the first 10 validation IDs per class. On Intel Core i5-1335U, the 90 timed batch-one calls gave **8.4507 ms** median and **9.4056 ms** nearest-rank p95 against 50 ms and 100 ms. Repeated top classes matched exactly and the maximum score delta was **0.0** against `1e-6`. |
| Portability and artifact size | Passed | Windows CPU loaded the **176,859**-parameter, **2,167,673**-byte checkpoint. The fixed Colab CPU reference matched the top class with maximum score delta **1.1920928955078125e-7** against `1e-5`. All 329 validation results reconciled to the archived confusion counts with macro F1 delta **0.0** against `1e-6`. Phase 10 owns interface parity. |
| Evidence and interpretation | Complete | Independently verified all 12 files listed in `completed.json`. Visually checked the labeled confusion matrix, archived learning curves with epoch 12 marked, and all 12 errors. The final report records observed patterns, limits, and the target misses. |

The closure review rehashed the completion record and all 12 files in `artifacts/model/phase9/baseline-001-epoch12/`. The completion record SHA-256 is `bbbac3bd7d8e6e2f76e23806a6733c31f1351f138b6febc593b80f8c02a0b7f2`. The frozen checkpoint and recorded targets matched TP-19. Phase 10 awaits separate authorization. Any test-informed changes require a new approved evaluation plan.
