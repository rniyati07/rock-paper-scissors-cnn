# Rock–Paper–Scissors Image Classification with a CNN

This learning project will train a custom convolutional neural network to classify a still image of one hand as **Rock**, **Paper**, or **Scissors**. It follows the full deep learning workflow so students can explain how data quality, CNN architecture, and evaluation choices affect the result.

**Status** · Phases 1–9 are closed. TP-20 technical verification passed for frozen `baseline-001` epoch 12. The owner accepted the evaluation with held-out accuracy of **96.3415%** and macro F1 of **0.963545**, both below their approved 0.97 floors. All class recall and latency targets were met. Phase 10 awaits separate authorization. [Phase 9 verification](docs/05_TEST_PLAN.md#phase-9-verification)

## Scope and learning outcomes

The planned system will audit and split the dataset, train a small CNN from scratch, compare controlled improvements, and evaluate one frozen model on held-out data. A local CLI and Gradio demo will accept PNG and JPEG (`.jpg` and `.jpeg`) and return a predicted gesture and model score. The project focuses on still-image classification and local inference. Webcam recognition, gesture localization, pretrained models, and cloud deployment are outside the initial scope.

Students will learn to detect leakage, reason about image tensors and convolutions, interpret learning curves and per-class errors, reproduce an experiment, and explain the model’s limits.

## Dataset and attribution

The sole dataset is **Rock–Paper–Scissors Images** by Julien de la Bruère-Terreault (DrGFreeman), released under **CC BY-SA 4.0**. The acquired ZIP contained two byte-identical sets of 2,188 RGB PNGs at 300 × 200 pixels. Phase 2 retained 726 Rock, 712 Paper, and 750 Scissors images in the eligible inventory. Published class counts differ across source descriptions. The green background and limited variation in lighting and environment constrain claims about unfamiliar scenes. [Kaggle dataset](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors) · [Creator’s dataset overview](https://github.com/DrGFreeman/rps-cv-data-science#dataset) · [Observed counts and validation](docs/05_TEST_PLAN.md#phase-2-execution-evidence) · [Dataset license](https://creativecommons.org/licenses/by-sa/4.0/)

The CC BY-SA notice applies to the dataset. A software license for this repository is pending approval.

## Stack and workflow

| Tool | Planned role |
| --- | --- |
| Python 3.13 and TensorFlow/Keras | Shared data pipeline, custom CNN, training and `.keras` model persistence |
| Local VS Code and Jupyter | Development, dataset validation and EDA, tests, final evaluation, and inference |
| Google Colab, GPU when available | Full epoch-based training, training-time validation, and controlled training experiments |
| Pytest, Git, and GitHub | Automated checks, versioned configuration and code, and review |
| CLI and Gradio | Local single-image prediction from the same evaluated bundle |

The proposed workflow is **validate and explore → freeze grouped splits → preprocess and train a baseline → compare by validation macro F1 → freeze the selected model → evaluate locally → demonstrate local inference**. Colab uses the same repository code and receives only the training and validation files and filtered manifests. The reserved test partition stays local. The CNN and its input resolution remain provisional until data and model design reviews.

## Proposed repository structure

| Path | Purpose |
| --- | --- |
| `docs/` | Planning documents and future reports |
| `notebooks/` | Guided EDA, Colab training entry point, and analysis |
| `src/rps/` | Shared data, model, training, evaluation, and inference modules |
| `configs/`, `tests/` | Versioned run settings and Pytest checks |
| `data/`, `artifacts/` | Local datasets, manifests, checkpoints, and run evidence. Raw data and bulk artifacts stay outside Git. |

## Documentation and roadmap

| Document | Purpose |
| --- | --- |
| [Product Requirements](docs/01_PRD.md) | Scope, objectives, requirements, and acceptance criteria |
| [Technical Requirements](docs/02_TRD.md) | Technical design and requirement traceability |
| [Dataset Design](docs/03_DATASET_DESIGN.md) | Provenance, curation, split, and preprocessing contracts |
| [Implementation Plan](docs/04_IMPLEMENTATION_PLAN.md) | Phase dependencies and review checkpoints |
| [Test Plan](docs/05_TEST_PLAN.md) | Verification cases, tolerances, and release gates |
| [Contributor guidance](AGENTS.md) | Repository development and review rules |

**Phase 0** closes after review of the planning documents. **Phases 1–4** cover learning and setup, dataset validation, EDA, and splitting. **Phases 5–8** cover CNN design, baseline training, validation analysis, and controlled improvement. **Phases 9–11** cover final evaluation, the local demo, and integration. Each phase requires human approval before work advances.

## Running the project

### Local setup in Windows PowerShell

Use an existing 64-bit Python 3.13 installation. From the project root, run the following to recreate the local environment and verify it.

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install --upgrade pip
.\.venv313\Scripts\python.exe -m pip install --timeout 90 -r requirements.txt
.\.venv313\Scripts\python.exe -m pip check
.\.venv313\Scripts\python.exe -m ipykernel install --sys-prefix --name rps-cnn-313 --display-name 'Python 3.13 (RPS CNN)'
.\.venv313\Scripts\python.exe -m pytest -q -s
```

If the launcher does not find Python 3.13, invoke its `python.exe` directly for the first command. The local stack was verified on Python 3.13.3 with TensorFlow 2.21.0, Keras 3.13.2, and NumPy 2.4.6. VS Code defaults to `.venv313`. If an open workspace retained an earlier selection, use **Python: Select Interpreter** to choose `.venv313\Scripts\python.exe`. The original `.venv` remains available for rollback. [Phase 1 test evidence](docs/05_TEST_PLAN.md#phase-1-execution-evidence)

### Phase 1 notebooks

Open the [prerequisite notebook](notebooks/00_prerequisite_learning.ipynb) in VS Code, select **Python 3.13 (RPS CNN)**, and run all cells. If the kernel name is hidden, choose **Python Environments** and select `.venv313\Scripts\python.exe`. The notebook prints the active interpreter. The exercises and reflection questions are available for self-directed practice.

### Colab verification and Windows portability

1. In Colab, use **File → Upload notebook** to open the [verification notebook](notebooks/00_colab_verification.ipynb). Connect to the existing Python 3.13 GPU runtime and run all cells in order. The cells report device visibility and `pip check`. Record any version mismatch or dependency conflict before changing packages. The fixed model runs on CPU for the comparison.
2. Once the same-runtime check passes, download `phase1_smoke.keras` and `phase1_reference.json` from the printed directory using the Colab Files panel. Place the pair from that run in `artifacts/phase1/colab/` in the Windows workspace.
3. In PowerShell at the project root, run the portability test. It checks the file hash, framework versions, top class, and unrounded CPU scores against the Colab export. The maximum allowed absolute score difference is `1e-5`. The ordinary local test run skips this case until the artifact directory is provided.

```powershell
$env:RPS_COLAB_SMOKE_DIR = 'artifacts/phase1/colab'
.\.venv313\Scripts\python.exe -m pytest -q -s -k colab_export
```

Record the hosted notebook and Windows results in the [Test Plan](docs/05_TEST_PLAN.md#phase-1-execution-evidence).

### Phase 2 dataset validation

From the project root, run the approved archive through the local Python 3.13 environment. The command preserves the download and writes the raw copy, inventory, and validation results to Git-ignored paths keyed by the archive’s SHA-256.

```powershell
.\.venv313\Scripts\python.exe -m src.rps.dataset "$env:USERPROFILE\Downloads\archive (4).zip"
.\.venv313\Scripts\python.exe -m pytest tests/test_dataset.py -q
```

Review the checks and observed counts in the [Test Plan](docs/05_TEST_PLAN.md#phase-2-execution-evidence).

### Phase 3 exploratory data analysis

Open [01_eda.ipynb](notebooks/01_eda.ipynb) in VS Code, select **Python 3.13 (RPS CNN)**, and run all cells. The notebook verifies the approved archive and inventory, then prints the local figure and review directories. From the project root you can also execute it with a fresh kernel from PowerShell.

```powershell
.\.venv313\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('notebooks/01_eda.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='rps-cnn-313').execute()"
.\.venv313\Scripts\python.exe -m pytest -q
```

The local `image-review.csv`, `pair-review.csv`, and `calibration-review.csv` contain the owner's recorded case decisions. The accompanying `review-policy.json` records the approved waiver for the remaining cases. Rerunning validates those records and regenerates the versioned inventory, group map, and review snapshot. The output `summary.json` lists their filenames and checksums. [Phase 3 evidence](docs/05_TEST_PLAN.md#phase-3-execution-evidence)

### Phase 4 owner execution

Use PowerShell from the repository root, the existing `.venv313`, and the local Phase 3 release. [configs/data.json](configs/data.json) pins the dataset, inventory and group hashes. Its 96 × 144 resolution and augmentation ranges are candidates until you review the training previews. Only aggregate counts, hashes, check results and training-preview observations are needed for reporting.

**1. Run the local verification suite.** The split, preprocessing and staging tests use temporary fixtures. The three test files cover TP-07 through TP-11. Expect a passing Pytest summary and exit code zero. Pytest writes temporary test outputs.

```powershell
$py = '.\.venv313\Scripts\python.exe'
& $py -m pytest tests/test_split.py tests/test_preprocessing.py tests/test_phase4_stage.py -q
```

**2. Generate and audit the candidate.** The [Phase 4 command module](src/rps/phase4.py) calls the group allocator in [dataset.py](src/rps/dataset.py). It reads the approved inventory and groups, preserves each whole group, and targets 70:15:15 by image count. Run each command after the previous one succeeds.

```powershell
& $py -m src.rps.phase4 split --config configs/data.json
& $py -m src.rps.phase4 audit --config configs/data.json --regenerate
```

Expect JSON with `split_version`, manifest `sha256`, per-class counts, ratio deviations, and overlap counts. Review the totals against 2,188 images (726 Rock, 712 Paper, 750 Scissors). Every partition must contain all three classes, regeneration must match byte-for-byte, and all four overlap counts must be zero. The local assignments are in `data/manifests/<dataset_id>/splits/<split_version>/split.csv`. The aggregate evidence is in `artifacts/data/phase4/<split_version>/audit.json`. Below, **the evidence directory** means this latter directory.

**3. Freeze the reviewed split.** If you accept the candidate, enter the full manifest `sha256` from the audit. Success prints the verified identity and writes `frozen.json` in the evidence directory. The full assignment CSV and all test images stay local.

```powershell
$splitHash = Read-Host 'Paste the reviewed manifest sha256'
& $py -m src.rps.phase4 freeze --config configs/data.json --expected-sha256 $splitHash
```

**4. Review the training previews.** Open [04_data_preprocessing.ipynb](notebooks/04_data_preprocessing.ipynb) in VS Code. Select **Python 3.13 (RPS CNN)**, restart the kernel and run all cells. [preview.py](src/rps/preview.py) selects seeded training rows and displays the original, candidate size, 128 × 128 alternative, and each augmentation separately. [preprocessing.py](src/rps/preprocessing.py) provides the shared decoder and the `tf.data` batch builder tested in step 1.

Expect two PNG grids, `preview-summary.json` in the evidence directory, and a candidate contract SHA-256. Check shape, float32 range, class mapping, finger visibility, clipping, padding and lighting. The baseline pipeline defaults to augmentation disabled. Horizontal flip is displayed as a trial. If you change the candidate dimensions or transform settings in `configs/data.json`, restart and rerun the notebook to review the new candidate.

**5. Approve and freeze the preprocessing contract.** Run this only when you accept the candidate and its training previews. Enter the contract SHA-256 printed by that notebook run.

```powershell
$contractHash = Read-Host 'Paste the reviewed preprocessing contract SHA-256'
& $py -m src.rps.phase4 approve-contract --config configs/data.json --expected-sha256 $contractHash
```

Success prints the contract hash and frozen record path. Under `contracts/<version>/` in the evidence directory, `frozen.json` binds the settings to the frozen split, preprocessing source hash and preview evidence. `approved-preview.json` preserves the reviewed training IDs and figure hashes.

**6. Build the Colab bundle locally.** This requires both freeze records and the original train and validation files. The command checks their hashes and packages the filtered assignments, corresponding PNGs, contract, source files, runtime requirements and a CPU reference tensor from one training image.

```powershell
& $py -m src.rps.phase4 stage --config configs/data.json
```

Expect the train and validation counts to match the split audit. The command prints the ZIP path and `archive_sha256`. Under `staging/<bundle-version>/` in the evidence directory it writes `phase4-stage.zip` for upload and `staging-audit.json` for the local record.

**7. Verify on a fresh hosted Colab runtime.** Use Python 3.13 with the matching versions of TensorFlow, Keras, NumPy and Pillow from `requirements.txt`. In the Colab Files panel, upload only `phase4-stage.zip` to `/content/`. Run this cell and paste the ZIP hash printed locally in step 6.

```python
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

archive = Path("/content/phase4-stage.zip")
expected = input("Local archive_sha256: ").strip()
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError("Upload checksum mismatch")

directory = Path("/content/rps-phase4")
directory.mkdir(exist_ok=False)
with ZipFile(archive) as bundle:
    bundle.extractall(directory)
subprocess.run(
    [sys.executable, "-B", "-m", "src.rps.phase4", "verify-stage",
     "--root", str(directory), "--archive", str(archive), "--expected-sha256", expected],
    cwd=directory, check=True,
)
print((directory / "colab-verification.json").read_text())
```

The verifier checks compatibility, file membership, and hashes before tensor comparison. A successful report includes `"status": "passed"`, the split and contract hashes, the development sample ID, runtime, counts, tensor shape and dtype, and maximum absolute difference on the normalized scale (at most `1e-5`). Download `/content/rps-phase4/colab-verification.json` and save it next to the local staging audit. If execution stops, share the error and completed steps. For phase review, provide the Pytest summary, aggregate split audit, approved preview observations and contract hash, staging audit, and Colab result.

### Phase 5 owner execution

Use PowerShell from the repository root with `.venv313` and the saved Phase 4 staging audit and ZIP in the same directory. The model consumes the normalized Phase 4 tensor directly. [Model design](docs/06_MODEL_DESIGN.md) · [Baseline configuration](configs/baseline.json)

**1. Run the model tests.** `tests/test_model.py` uses synthetic tensors and Pytest's temporary directory for its untrained reload check. Expect six passing checks and exit code zero.

```powershell
$py = '.\.venv313\Scripts\python.exe'
& $py -m pytest tests/test_model.py -q
```

**2. Record the local CPU smoke evidence.** The smoke command in `src/rps/model.py` verifies and reads the fixed training-reference tensor from the Phase 4 bundle. Choose a new output directory for each attempt that produces evidence.

```powershell
$audit = 'artifacts/data/phase4/b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb/staging/abcf3bf9f3172fe6101775e151d47b342657f27f2d59afd788172abc315a8e9e/staging-audit.json'
& $py -m src.rps.model smoke --config configs/baseline.json --stage-audit $audit --output-dir artifacts/model/phase5
```

Expect JSON with 176,859 parameters, input `[null,96,144,3]`, output `[null,3]`, and a CPU reload difference of at most `1e-6`. The command writes `summary.txt` with the layer dimensions and counts, `smoke.json` with the frozen identities and measurements, and `untrained.keras` for serialization evidence. Share the Pytest summary and the two text evidence files for Phase 5 review. The model artifact is untrained.

### Phase 6 owner execution

Use the repository root in PowerShell, the existing `.venv313`, and the approved Phase 4 staging ZIP beside its audit. Follow the steps in order. [Experiment plan](docs/07_EXPERIMENT_PLAN.md) · [Experiment log](docs/08_EXPERIMENT_LOG.md)

**1. Run local verification before training.** These tests use small fixtures and temporary files. Expect exit code zero and a passing Pytest summary covering epoch recovery, whole-validation metrics, and bundle integrity.

```powershell
$py = '.\.venv313\Scripts\python.exe'
& $py -m pytest tests/test_train.py tests/test_evaluate.py tests/test_artifacts.py -q
```

**2. Prepare the source ZIP.** The local command in `src/rps/train.py` checks the frozen baseline identities and prepares the source files for Colab. It prints the ZIP hashes and writes `phase6-source.zip` and `input-audit.json` under `artifacts/model/phase6/input/`. A fresh output directory is required for a new preparation attempt.

```powershell
$audit = 'artifacts/data/phase4/b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb/staging/abcf3bf9f3172fe6101775e151d47b342657f27f2d59afd788172abc315a8e9e/staging-audit.json'
& $py -m src.rps.train prepare --config configs/baseline.json --stage-audit $audit --output-dir artifacts/model/phase6/input
```

**3. Execute the training notebook in hosted Colab.** Open [02_colab_train.ipynb](notebooks/02_colab_train.ipynb) in a Python 3.13 GPU runtime. Upload the source ZIP and the approved `phase4-stage.zip` to `/content/`. Run each cell in order. Enter the two expected hashes from the input audit, install and verify the notebook's exact pins, mount Drive, and choose a unique run ID such as `baseline-001`. Start with mode `new`. Expect verification of 1,531 training and 329 validation rows before any training, then 15 epoch reports with finite metrics. The notebook displays the learning curves and the selected epoch.

The persistent directory is `/content/drive/MyDrive/rps-cnn/phase6/<run-id>/`. It contains the completed epoch records and checkpoints, `history.csv`, `learning-curves.png`, `recovery.json`, and `run.json`. After an interruption, use the same ID and mode `resume` following the notebook setup. The command verifies saved weights and optimizer state. If there is no recoverable completed epoch, retain that attempt and use a fresh run ID. Run one instance per ID.

**4. Download and verify the export.** Use the hosted ZIP filename and digest printed in the notebook. Save the ZIP under `artifacts/model/phase6/imports/`. The command in `src/rps/artifacts.py` verifies the archive and its contents, reloads the trained `best.keras` on local CPU, and compares scores on the bundled validation reference. The example uses the default export name for `baseline-001`. Substitute the actual filename for a different ID or recovered export.

```powershell
$exportHash = Read-Host 'Paste the export ZIP SHA-256 printed in Colab'
& $py -m src.rps.artifacts verify-cpu --bundle artifacts/model/phase6/imports/baseline-001-export.zip --expected-sha256 $exportHash
```

Expect exit code zero, matching top-class indices, and a maximum absolute score difference at most `1e-5`. The verifier saves `local-verification.json` beside the ZIP. Share the Pytest summary, Colab run record, learning curves, and local verification report for the Phase 6 evidence review.

### Phase 7 owner execution

Use the repository root in PowerShell and the existing `.venv313`. This phase replays the trained checkpoint on the frozen validation partition and measures score sensitivity to two controlled image probes. [Diagnostic protocol](docs/07_EXPERIMENT_PLAN.md#phase-7-validation-diagnostics)

**1. Run the local tests.** Expect a passing Pytest summary and exit code zero. The tests use small fixtures and temporary files to check existing metric and export behavior, replay alignment, and the diagnostic review gate.

```powershell
.\.venv313\Scripts\python.exe -m pytest tests/test_evaluate.py tests/test_artifacts.py tests/test_validation_analysis.py -q
```

**2. Replay and review validation.** Open [03_validation_analysis.ipynb](notebooks/03_validation_analysis.ipynb) in VS Code, select **Python 3.13 (RPS CNN)** (`rps-cnn-313`), and run sections 1–3 in order. The setup cell points to `artifacts/model/phase6/imports/baseline-001-export.zip` and the frozen Phase 4 `phase4-stage.zip`. Both ZIPs must be available locally. The replay checks both ZIP hashes and the full checkpoint SHA-256, then scores the 329 validation images on CPU with augmentation disabled.

Expect 11 batches with 9 images in the last batch and class supports of 109 Rock, 107 Paper, and 113 Scissors. Review independent metric agreement within `1e-12` and the local macro F1 difference from recorded Colab epoch 12 within `1e-6`. Compare confusion counts and examine the one archived Colab CPU reference. Pause before variant scoring if a comparison differs unexpectedly. Review the archived learning curves, the selected and last epoch metrics, and the observed error gallery.

**3. Review, freeze, and score the probes.** Run section 4 and inspect the three preview grids. In `diagnostics-review.csv`, enter `include` or `exclude` for each of the 108 pairs and supply a reason for every exclusion. Keep IDs and case fields intact. In section 5 paste the displayed plan SHA-256 to freeze the review. In section 6 paste the resulting frozen SHA-256 to score eligible pairs. Review per-class and overall counts, prediction flips, and true-class score changes. In section 7 enter the measured findings and separate ranked hypotheses for later review.

The notebook writes evidence to `artifacts/model/phase6/validation/baseline-001/`. A restart can reload the saved replay summary. Use a fresh output directory for a new attempt. The directory contains `validation-summary.json`, `predictions.csv`, `per-class.csv`, the curves, confusion and error figures, the diagnostic plan, previews, review CSV and frozen JSON, `diagnostics.csv`, `diagnostics-summary.json`, and `validation-report.md`. Keep the saved notebook outputs clear so image grids and results stay in the Git-ignored evidence directory. Share the Pytest summary, metric comparisons, review digest, diagnostic aggregates, and final report for TP-17 review.

### Phase 8 owner execution

Use Windows PowerShell from the repository root with `.venv313`, the frozen Phase 4 staging ZIP and audit, the verified Phase 6 baseline export, and the Phase 7 validation evidence. Full training uses a hosted Colab Python 3.13 Tesla T4 runtime. Keep the local evidence under `artifacts/` and upload only the two ZIPs specified in step 5. [Experiment protocol](docs/07_EXPERIMENT_PLAN.md#phase-8-controlled-comparisons) · [Experiment log](docs/08_EXPERIMENT_LOG.md#phase-8-registered-attempts)

**1. Run the local test suite.** Expect a passing Pytest summary and exit code zero. Share the actual summary and preserve any failures for review.

```powershell
$py = '.\.venv313\Scripts\python.exe'
$p8 = 'artifacts/model/phase8'
$p7 = 'artifacts/model/phase6/validation/baseline-001'
$base = 'artifacts/model/phase6/imports/baseline-001-export.zip'
$audit = 'artifacts/data/phase4/b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb/staging/abcf3bf9f3172fe6101775e151d47b342657f27f2d59afd788172abc315a8e9e/staging-audit.json'
$stage = Join-Path (Split-Path -Parent $audit) 'phase4-stage.zip'
& $py -m pytest -q
```

**2. Review the translation preview.** Inspect `translation-preview.png` and `translation-preview.json` under `$p8/translation`. There are two frozen training originals per class, each with four near-bound variants covering all horizontal and vertical shift sign combinations. Check that each variant preserves finger visibility and gesture readability. If accepted, enter the preview JSON SHA-256 printed by the command and a reference to your approval. The approval writes `translation-preview-approval.json`, which binds the reviewed preview to the registered training settings.

```powershell
& $py -m src.rps.phase8 translation-preview --stage $stage --out "$p8/translation"
$previewHash = Read-Host 'Paste the reviewed translation preview SHA-256'
$previewApproval = Read-Host 'Enter the owner approval reference for the reviewed preview'
& $py -m src.rps.phase8 translation-approve --dir "$p8/translation" --expected-preview-sha256 $previewHash --approval-ref $previewApproval
```

**3. Review, freeze, and score the border diagnostic.** Prepare `border-plan.json`, `border-review.csv`, and a `border-preview-<class>.png` for each class under `$p8/border`. For all 30 Phase 7 hard-mask-eligible cases, inspect the original, hard border, and gradual border. Enter `include` or `exclude` in the review CSV and give a reason for each exclusion. Preserve the case fields and IDs. Freeze using the printed plan SHA-256, then score using the printed `border-frozen.json` SHA-256. Review `border-pairs.csv` and `border-summary.json` for the frozen intersection, class-level counts, top-class flips and true-class score changes. The diagnostic uses the existing baseline checkpoint.

```powershell
& $py -m src.rps.phase8 border-prepare --baseline $base --stage $stage --phase7 $p7 --out "$p8/border"
$planHash = Read-Host 'Paste the reviewed border plan SHA-256'
& $py -m src.rps.phase8 border-freeze --dir "$p8/border" --expected-plan-sha256 $planHash
$frozenHash = Read-Host 'Paste the frozen border review SHA-256'
& $py -m src.rps.phase8 border-score --baseline $base --stage $stage --phase7 $p7 --dir "$p8/border" --expected-frozen-sha256 $frozenHash
```

**4. Prepare the registered experiment inputs.** Each command checks the frozen staging identities and writes a `phase8-source.zip` and `input-audit.json` to a fresh per-run directory. The second command requires the approved translation preview record. Check the printed `experiment_id` and save `source_archive_sha256` and `stage_archive_sha256` from its audit.

```powershell
& $py -m src.rps.train prepare-experiment --config configs/phase8-gap.json --stage-audit $audit --output-dir "$p8/input/gap-001"
& $py -m src.rps.train prepare-experiment --config configs/phase8-translate.json --stage-audit $audit --translation-approval "$p8/translation/translation-preview-approval.json" --output-dir "$p8/input/translate-001"
```

**5. Train `gap-001`, then `translate-001`.** Open [04_colab_experiments.ipynb](notebooks/04_colab_experiments.ipynb) via **File → Upload notebook** in hosted Colab. For each registered run, start with a fresh session, upload that run's `phase8-source.zip` and the approved `phase4-stage.zip` to `/content/`, and run the cells in order. Paste the local expected digests, check the registered run ID, and verify the exact package pins and actual Tesla T4 before mounting Drive and starting in `new` mode. Expect 1,531 train and 329 validation images per epoch, 48 optimizer steps per epoch, and 15 completed epochs with finite metrics. The notebook checks the history and displays the selected epoch, learning curves, export path, and export SHA-256.

Each Drive directory `/content/drive/MyDrive/rps-cnn/phase8/<run-id>/` retains completed epoch records, checkpoints, `run.json`, `history.csv`, `recovery.json`, and the export. Recover an interrupted run in `resume` mode with the same source ZIP, stage ZIP, runtime type, and ID. Preserve stopped or failed attempt records, errors, and any partial checkpoints. If recovery has no verified checkpoint, retain the attempt and review before registering a retry. Download each completed export to `$p8/imports/` with its printed SHA-256. Preserve the actual filename if a recovered export uses a different name.

**6. Compare locally on CPU.** Use both Colab exports and their SHA-256 values, the per-run source input directories, and the saved border evidence. If an attempt terminates without an export, replace that candidate flag and its arguments with `--failed-attempt <run-id> <path-to-saved-run.json>`. Use the actual saved record, including a stale `running` record if the session terminated. If no `run.json` was written, save a JSON record with `run_id`, `status` set to `failed`, and the observed `error`. Retain the failure evidence and continue the comparison if at least one candidate completed.

```powershell
$gapHash = Read-Host 'Paste the gap-001 export SHA-256 printed in Colab'
$translateHash = Read-Host 'Paste the translate-001 export SHA-256 printed in Colab'
& $py -m src.rps.phase8 compare --baseline $base --stage $stage --phase7 $p7 --border-dir "$p8/border" --expected-frozen-sha256 $frozenHash --input-dir "$p8/input" `
    --candidate gap-001 "$p8/imports/gap-001-export.zip" $gapHash `
    --candidate translate-001 "$p8/imports/translate-001-export.zip" $translateHash `
    --out "$p8/comparison"
```

Expect `comparison.json`, `comparison.md`, `learning-curves.png`, `generalization-gaps.png`, and provisional `selection.json` under `$p8/comparison`. Each locally verified run has its own `metrics.json`, `predictions.csv`, `diagnostics.csv`, `robustness.json`, `history.csv`, `learning-curves.png`, `benchmark.json` and `local-verification.json`. A local verification failure saves a separate failure record and excludes that candidate. If neither candidate passes, the comparison saves the evidence, returns exit code 1, and stops before selection. Verify sample coverage, the individual Colab CPU reference, the metric tolerances, the prespecified ranking, and equal probe IDs across models. Inspect train and validation curves at matched epochs and each selected epoch and the clean train and validation gaps for those checkpoints. Share the Pytest summary, review hashes, input audits, run and recovery records, actual export digests, comparison, and benchmark evidence for review.

**7. Record the pre-test gate.** The owner approved TP-19 on December 4, 2026. The command below records the gate after explicit sign-off and verifies the reviewed selection and its evidence. The completed record is `$p8/pretest-approval.json`. Reserved test evaluation requires separate owner authorization. [TP-18 and TP-19](docs/05_TEST_PLAN.md#phase-8-verification)

```powershell
$selectionHash = Read-Host 'Paste the reviewed selection.json SHA-256'
$pretestApproval = Read-Host 'Enter the owner pre-test approval reference'
& $py -m src.rps.phase8 freeze --selection "$p8/comparison/selection.json" --expected-sha256 $selectionHash --approval-ref $pretestApproval --out "$p8/pretest-approval.json"
```

### Phase 9 owner execution

The authorized first run and owner-approved closure were recorded on December 4, 2026. Its published evidence is under `artifacts/model/phase9/baseline-001-epoch12/`. Use the notebook's read-only review cells for this run. [Final report](docs/10_FINAL_REPORT.md)

Use Windows PowerShell at the repository root with the pinned `.venv313` environment on the approved Intel Core i5-1335U CPU. The evaluator uses the TP-19 approval, reviewed selection, original baseline export, approved Phase 4 development ZIP, and the local frozen data and Phase 4 records. [TP-20](docs/05_TEST_PLAN.md#phase-9-verification)

**1. Run the fixture checks and regression suite.** Phase 9 tests build temporary approvals, manifests, PNGs, and outputs. The Phase 1 hosted smoke input is optional. Unset its environment variable for this run to keep the suite local to its fixtures and repository source. Expect zero exit status and retain the actual summary.

```powershell
$py = '.\.venv313\Scripts\python.exe'
Remove-Item Env:RPS_COLAB_SMOKE_DIR -ErrorAction SilentlyContinue
& $py -B -m pytest -q
```

**2. Evaluate once after separate approval for reserve access.** Use the command below or the opt-in run cell in [04_final_evaluation.ipynb](notebooks/04_final_evaluation.ipynb) with the **Python 3.13 (RPS CNN)** kernel. Enter the reference to the separate authorization. The evaluator records this operator-supplied reference and independently verifies the pinned TP-19 record, frozen identities, and CPU portability before it reads the split manifest or opens test images. It scores all 328 images using the frozen preprocessing. Latency and repeatability use the approved validation panel.

```powershell
$py = '.\.venv313\Scripts\python.exe'
$p8 = 'artifacts/model/phase8'
$stage = 'artifacts/data/phase4/b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb/staging/abcf3bf9f3172fe6101775e151d47b342657f27f2d59afd788172abc315a8e9e/phase4-stage.zip'
$out = 'artifacts/model/phase9/baseline-001-epoch12'
$reserveApproval = Read-Host 'Enter the separate owner approval reference for reserve access'
& $py -B -m src.rps.final_evaluation run `
  --approval "$p8/pretest-approval.json" --selection "$p8/comparison/selection.json" `
  --bundle 'artifacts/model/phase6/imports/baseline-001-export.zip' `
  --stage $stage --out $out --authorization-ref $reserveApproval
```

The CLI prints a JSON summary and writes `completed.json` with evidence checksums when verification passes. `targets_passed` and the individual checks report actual quality and latency outcomes independently of the execution status. A verified run with a target miss still exits zero so its results can be reviewed. An integrity or verification failure exits nonzero and records `failure.json` when the attempt directory is writable.

| Evidence | Files under the attempt directory |
| --- | --- |
| Gate, data, runtime and CPU checks | `reserve-start.json`, `input-verification.json`, `development-verification.json`, `benchmark.json` |
| Held-out predictions and reconciled metrics | `predictions.csv`, `metrics.json`, `per-class.csv` |
| History, figures, and report | `history.csv`, `learning-curves.png`, `confusion-matrix.png`, `misclassifications*.png`, `evaluation-report.md` |
| Published completion record | `completed.json` |

**3. Review saved evidence.** Open the notebook with the execution switch left off. Verify that all reported hashes match, 328 rows reconcile to 109 Rock, 107 Paper, and 112 Scissors, and all TP-20 checks are accounted for. Review the gallery and record visible patterns and uncertainty. Share the Pytest summary, aggregate metrics, target outcomes, and observations for closure review. Keep per-image evidence and notebook outputs local.

**Interruption recovery.** Preserve the attempt directory. If `completed.json` exists, use it to verify and review the saved run. If completion and `reserve-start.json` are both absent, the evaluator had not reached reserve access. After diagnosing the issue, choose an unused attempt directory. If `reserve-start.json` exists without completion, preserve the partial evidence and review the failure with the owner before deciding whether an explicitly authorized retry is warranted. The evaluator never resumes or replaces an existing attempt.

### Later phases

| Section | Details will be added when verified |
| --- | --- |
| Inference | Phase 10 will add CLI and Gradio launch commands and supported input limits. |

Reproducibility checks will record the code revision, archive and split checksums, versions, resolved configuration, class mapping, and seeds. Pytest will check deterministic contracts, artifact reload, and inference behavior. Human review will verify curation decisions, visual evidence, controlled comparisons, and the pre-test approval for model-quality targets, latency budgets, and repeatability tolerances. [Test Plan](docs/05_TEST_PLAN.md)
