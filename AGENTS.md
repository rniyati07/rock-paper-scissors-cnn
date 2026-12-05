# Repository instructions for Codex

## Project and sources of truth

This project teaches the full image-classification lifecycle through a custom TensorFlow/Keras CNN trained from scratch on DrGFreeman’s Rock–Paper–Scissors Images, the sole approved dataset. Use Python 3.13, Jupyter, Pytest, Git and GitHub, and `.keras` artifacts. The final deliverables include local evaluation and local CLI and Gradio still-image prediction.

- Use the [PRD](docs/01_product_requirements.md) for scope, requirement IDs, and acceptance criteria. Use the [TRD](docs/02_technical_requirements.md) for technical constraints and architecture. Use the [dataset design](docs/02_technical_requirements.md#dataset-design) for data contracts, the [Implementation Plan](docs/03_implementation_plan.md) for phase gates, the [Evaluation Report](docs/04_evaluation_report.md) for verified results, and the [User Guide](docs/05_user_guide.md) for execution and archival replay.
- Phase 0 included review of the original Test Plan, this file, and the initial README before implementation. Both inference interfaces accept JPEG/JPG as well as PNG. Record later refinements and raise conflicts for review before changing approved decisions or evidence.

## Workflow for each phase

1. Confirm authorization for the current phase. Read the relevant specifications and inspect the affected code, repository state, and existing evidence.
2. Explain the prerequisite concepts, proposed approach, significant decisions and alternatives, and expected outputs. List intended file changes, dependencies, ordered implementation tasks, and acceptance IDs.
3. Wait for human approval of the phase implementation plan before changing code. Implement in small, reviewable steps.
4. Explain important code, tensor shapes, mathematical operations, and the design rationale. Give exact execution steps and applicable checks from the Implementation Plan and the approved test protocols in the historical archive. From Phase 4 onward, follow the user-executed workflow below.
5. Report the phase and status, files changed, decisions and evidence by requirement and check ID, commands and actual results, and unresolved issues or unrun checks. Update relevant documentation and stop for review. A phase is complete only when required evidence exists and a human approves it. Start each subsequent phase only with explicit approval.

Integrate self-directed learning and practical exercises throughout development. In Phase 1, use the [prerequisite notebook](notebooks/00_image_basics.ipynb) to cover NumPy arrays, indexing and dimensions, image loading and visualization, RGB representation, pixel normalization, tensor creation and shapes, batch dimensions, a simple forward pass, and basic loss. Verify notebook execution for TP-02. Exercise inputs stay outside the project dataset and model evaluation.

### User-executed workflow from Phase 4 onward

- Codex designs and implements the approved Python modules, scripts, notebooks, configurations, and automated tests. The project owner executes the deliverables and checks in the specified local or Colab environment. Codex needs explicit authorization to execute project scripts, notebooks, automated tests, data-processing pipelines, training, or evaluation.
- For each executable deliverable, provide its file path and purpose, required inputs and prerequisites, execution environment, and exact commands or notebook steps. Include expected terminal or notebook output, expected generated file paths and purposes, success criteria, and verification instructions.
- Wait for the project owner's actual execution results before recording test outcomes, drawing conclusions from runs, or closing a phase. Keep unrun checks pending. Phase closure and entry to the next phase still require explicit approval.

## Implementation and verification

- Write code an undergraduate can trace from the entry point to the output. Prefer focused functions, explicit names, direct control flow and shared project logic. Explain why a safeguard or mathematical operation is needed. Introduce an abstraction only when it removes real duplication or clarifies a responsibility.
- Put concepts, tensor exercises and interpretation in notebooks. Put reusable logic in modules. Keep the README focused on the project and quickstart, and keep detailed commands and local evidence paths in the owner runbook and local user guide.
- Before moving or simplifying a file, check whether a loader, recorded checksum, source archive or notebook replay depends on its path or bytes. Preserve those identities and document any refactor that requires a separately reviewed identity. Use temporary or approved development fixtures to establish parity.
- Use simple, readable modules under `src/rps/`. Keep reusable logic in modules, and let notebooks explain concepts, explore data, call shared code, and record findings. Use local VS Code for development, data preparation, testing, offline evaluation, and inference. Run all full epoch-based training, training-time validation, and training experiments in Colab from the same code revision and compatible runtime.
- Preserve the raw archive and original labels. Record anomalies, reviewed exclusions, and evidence-backed label decisions. Use SHA-256 file and decoded-pixel hashes, straightforward perceptual hashes, manual candidate review, and simple group assignment. Preserve group integrity and three-class split coverage. Record any reviewed change to a frozen split or approved model artifact under a new identity.
- Before splitting, limit archive-wide inspection to curation, validation, descriptive inventory and group discovery. After freeze, use train for model-facing EDA, preprocessing and augmentation previews, and validation for comparisons and selection. Reserve test data for approved final evaluation and subsequent error analysis. Keep test images, per-image test labels, and unfiltered manifests local. Apply augmentation to training only. Share deterministic preprocessing and the class mapping across all paths.
- Establish an unaugmented baseline, register controlled changes and tie rules, and record failed and neutral runs. For both checkpointing and model selection, compute macro F1 over the entire validation split or an equivalent accumulated confusion matrix. Batch-level F1 averages are invalid. Freeze the selected artifact and obtain approval for quality targets, latency budgets, repeatability and interface parity tolerances before test access.
- Use Pytest for suitable deterministic checks and manual review for visual and statistical evidence. Record each phase’s tolerance and rationale before comparison. Preserve failures and investigate before proposing a reviewed protocol change. Validate `.keras` export and local CPU reload, verify PNG/JPG/JPEG and EXIF handling through the shared predictor, and compare interface scores before display rounding.
- Keep configuration, CSV history, JSON metadata and Markdown evidence simple and versioned where appropriate. Record code, data, split, runtime and artifact identities. Verify dependencies in both runtimes before adopting or changing pins. Keep raw data, unfiltered manifests, credentials and bulk artifacts out of Git. Commit or push only with explicit approval and preserve unrelated user changes.
- After establishing context, read the files relevant to the current phase, reuse stable logic, and avoid broad rewrites or repeating whole files in reports. Keep explanations focused on decisions and concepts the learner needs. Update the README, tests, and phase evidence as their owning work changes.

## Prohibited actions

- Introducing alternate datasets, synthetic data for model development, pretrained models, or unnecessary tooling. Changes to finalized decisions or project scope require explicit approval.
- Beginning an unapproved phase, opening the reserve for development, running full training locally, or silently changing raw data, labels, frozen splits, or approved artifacts.
- Fabricating results, concealing failed checks, exposing credentials, committing disallowed files, or marking incomplete or unapproved work as complete.
