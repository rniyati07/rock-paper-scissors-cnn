# Implementation plan

**Project status · CNN v1 complete.** The project owner accepted TP-23 and closed Phase 11 on December 5, 2026. [Final acceptance](04_evaluation_report.md#final-acceptance)

Follow the phase order below. Before implementation, the owner reviews the design, scope, expected outputs and acceptance checks. From Phase 4 onward, the owner normally runs the deliverables in the specified environment. Codex executes scripts, notebooks or tests only with explicit authorization. Each closure requires actual evidence and owner approval. Starting the next phase also requires separate approval.

## Roadmap and gates

| Phase | Deliverable and exit check | Status |
| --- | --- | --- |
| 0 · Planning | Review product and technical requirements, test approach, repository instructions and initial README. | Planning baseline established |
| 1 · Environment and learning | Set up Python 3.13 locally and in Colab, verify CPU/GPU and model reload, and run the image-basics notebook. TP-01–02. | Closed |
| 2 · Dataset acquisition | Preserve and authenticate the approved ZIP, reconcile every entry, review anomalies and record exact duplicate lineage. TP-03–05, acquisition portion. | Closed |
| 3 · Exploration | Reproduce figures, review labels and near duplicates, freeze grouping policy and disclose residual session uncertainty. Complete TP-04–06. | Closed |
| 4 · Split and preprocessing | Regenerate the frozen grouped split, audit isolation, approve preprocessing and training previews, and verify the sealed development stage in Colab. TP-07–11. | Closed |
| 5 · Architecture | Verify the approved tensor signatures, parameter count, finite forward pass and exact local serialization behavior. TP-12–13. | Closed |
| 6 · Baseline | Train the unaugmented CNN in Colab and verify checkpoint recovery, whole-validation metrics, export and CPU parity. Recheck TP-08 and TP-14–16. | Closed |
| 7 · Validation analysis | Replay the full validation split, reconcile metrics and record ranked hypotheses from the reviewed diagnostic cases. TP-17. | Closed |
| 8 · Controlled comparisons | Register one change per candidate, verify comparable evidence, apply the selection rule and obtain pre-test sign-off. TP-18–19. | Closed |
| 9 · Final evaluation | Use the separately authorized reserve once for the frozen model, report metrics and efficiency, and document misses and limits. TP-20. | Closed with two quality targets missed |
| 10 · Local inference | Verify shared CLI and Gradio behavior, error handling and the browser checklist using development fixtures. TP-21–22. | Closed |
| 11 · Integration and handoff | Verify a clean supported setup, trace the requirements to the recorded results, and obtain final sign-off. TP-23. | Closed with owner approval on December 5, 2026. |

Self-directed notebook exercises support every phase. TP-02 checks successful notebook execution. Written learner responses are optional.

## Decision order

1. Review the source, exclusions, group assignments and class coverage before freezing the split. Reconcile every image and require zero prohibited overlap.
2. Approve the deterministic preprocessing contract and inspect training-only augmentation previews before the baseline or experimental runs. Keep the reserved split out of hosted inputs.
3. Approve the baseline and experiment protocols before training. Preserve failed and interrupted attempts and require portable exports with auditable settings.
4. Review the comparison and the numerical thresholds before pre-test freeze. Keep reserve access behind its separate authorization. Evaluate using the frozen model and account for every target and limitation.
5. Compare both interfaces against the shared predictor. Include supported image formats, orientation, repeatability and actionable errors. Preserve the approved model and preprocessing for the final handoff.

## Handoff traceability

| Acceptance | Requirements | Accepted evidence |
| --- | --- | --- |
| AC-01 · Data completeness and isolation | FR-01–04, NFR-01, NFR-04 | TP-03–11 reconciled the 2,188 eligible images and verified grouping, frozen counts, zero prohibited overlap, and development-only staging. |
| AC-02 · Validation-based selection | FR-04–07, NFR-01, NFR-04 | TP-11–19 recorded the baseline and both candidates. The registered rule selected `baseline-001` epoch 12, and TP-23 reproduced the ranking. |
| AC-03 · Final evaluation | FR-07–08, NFR-03, NFR-04 | TP-19 and TP-20 bind the frozen result, efficiency and error review to the approved protocol. The owner accepted the completed evaluation with the accuracy and macro F1 targets recorded as missed. |
| AC-04 · Portable inference | FR-04, FR-07, FR-09–10, NFR-03 | CPU reload, actionable input errors and exact CLI/Gradio parity on four development fixtures were verified in TP-21–23 and the supporting portability checks. |
| AC-05 · Reproducible handoff | FR-01–10, NFR-01–04 | TP-23 verified run and data identities, the original source package, the tested working tree, notebook schemas, and a clean setup. The five project documents record the procedure and limitations. |

The owner accepted this handoff and the recorded TP-23 results. The frozen identities and historical evidence remain under their recorded revisions. [Product acceptance criteria](01_product_requirements.md#success-and-acceptance-criteria) · [Verified results](04_evaluation_report.md) · [Reproduction and archive](05_user_guide.md#historical-replay)
