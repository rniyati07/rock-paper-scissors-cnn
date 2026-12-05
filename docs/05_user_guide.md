# User guide

Run the local commands in PowerShell from the repository root. The notebooks use Python 3.13. Local tasks use the **Python 3.13 (RPS CNN)** kernel from `.venv313`. Hosted training uses Colab with the matching core package pins and the approved development package. [Notebook reading order](../notebooks/index.md)

## Local setup

If the environment already exists, reuse it. Gradio is optional for CLI-only use.

```powershell
py -3.13 -m venv .venv313
$py = '.\.venv313\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
# Optional local UI
& $py -m pip install -r requirements.txt -r requirements_ui.txt
```

In VS Code, select `.venv313\Scripts\python.exe` when the preconfigured kernel is unavailable. Use the pinned interpreter and dependencies when comparing numerical evidence.

## Inference prerequisites

The minimized workspace contains the four files below. For a fresh checkout, obtain them from the project owner. The private archive is needed for historical replay.

| File | Path from the repository root |
| --- | --- |
| Frozen export | `artifacts/models/baseline_001/baseline_export.zip` |
| Selection | `artifacts/experiments/registered_comparison_01/selection.json` |
| Pre-test approval | `artifacts/experiments/registered_comparison_01/pretest_approval.json` |
| Completed evaluation | `artifacts/evaluation/final/baseline_001_epoch_12/completed.json` |

```powershell
& $py -B -m src.rps.inference 'C:\path\to\gesture.jpg' --json
& $py -B -m src.rps.app --port 7860
```

Open the Gradio URL printed in the terminal and upload one PNG, JPG or JPEG up to 10 MiB and 24 megapixels. Check the preview and the three scores. Reset clears the image and result. Use Ctrl+C to stop the local server. If the port is busy, choose another. For model startup errors, verify all four files and the pinned environment. For an input error, check the format, file integrity, and size. Treat scores as uncalibrated model outputs. [Demo screenshot](assets/gradio_demo.png)

## Reproduce development workflows

The commands below describe owner-executed work. Use fresh output directories and obtain any required phase or replay approval first.

| Step | Inputs and procedure | Check |
| --- | --- | --- |
| Data and EDA | Use the original approved Kaggle ZIP. Run `python -m src.rps.dataset <zip>` locally. Review the EDA notebook and the saved evidence before any new archive-wide inspection. | Check the archive hash, the inventory and exclusions. |
| Split and preprocessing | The `data_staging` commands manage split, audit, freeze, contract approval and stage. Read the saved preview and audit in notebook 03. Restore the original review procedure for historical authoring. | Check group integrity, the contract, and the 1,860 development-only members. |
| Colab packages | Use the frozen stage and its audit. Prepare the baseline and each independently registered candidate. Notebook 04 loads the baseline source package. Notebook 06 loads a candidate package, with translation preview approval required for that run. | Match archive hashes, package pins and the recorded accelerator. Download the export and verify CPU reload locally. |
| Review saved results | Notebooks 05 and 07 default to reading saved evidence. Notebook 07’s one-time evaluator requires separate reserve authorization. | Reconcile selection, targets and measured outcomes from the existing records. |

```powershell
$stageDir = 'artifacts/preprocessing/grouped_70_15_15_v1/staging/train_validation_v1'
$audit = Join-Path $stageDir 'staging_audit.json'
& $py -m src.rps.train prepare --config configs/training/baseline.json --stage-audit $audit --output-dir artifacts/training/baseline_prepare_01
& $py -m src.rps.artifacts verify-cpu --bundle artifacts/models/baseline_001/baseline_export.zip --expected-sha256 5de20548ea0ebd2b5f65a61529921e35beba067faf47728b76ed427109d0e82c
```

Preparation writes `source.zip` and `input_audit.json`. Keep the development ZIP and source ZIP distinct. Use `python -m src.rps.train prepare-experiment --help` for candidate options.

For the saved setup check, open notebook 01 in Colab and run the verification cells with the pinned runtime. The resulting `smoke.keras` and `reference.json` belong in `artifacts/verification/environment/colab/`. In an authorized portability check, use the first environment variable below and `pytest -q -k colab_export` to verify the hosted pair on Windows CPU. The original notebook execution, upload steps and run commands are in the archived `reproduce_workflow.md`.

## Full local regression

```powershell
$env:RPS_COLAB_SMOKE_DIR = 'artifacts/verification/environment/colab'
$env:RPS_INFERENCE_EVIDENCE_DIR = 'artifacts/verification/inference/local_check_01'
& $py -B -m pytest -q -rs -p no:cacheprovider
```

Choose a previously unused direct subdirectory of `artifacts/verification/inference/`. Expect a regression summary plus `parity.json` and generated development fixtures. The two environment variables enable the saved Colab reload and live localhost interface checks. [Recorded regression](04_evaluation_report.md#final-minimized-regression)

## TP-23 handoff check

Use a disposable copy with the retained artifacts and follow the local setup steps in a new environment. Set both evidence variables above, then run the focused suite below. It covers the real CLI, live localhost Gradio and saved hosted CPU reload. The baseline CPU bundle verifier in the development section writes a fresh verification record, so run it against a copy of the export in a new directory.

```powershell
& $py -B -m pytest -q -rs -p no:cacheprovider tests/test_inference.py tests/test_training.py::test_colab_export_loads_on_windows_cpu
```

The recorded check passed all 18 focused cases. The private archive’s `tp23_handoff/` directory contains the test XML, installed package list, CPU reload and interface parity reports, development validation replay, frozen identifiers, working-tree file hashes and a checksum manifest. [TP-23 results](04_evaluation_report.md#tp-23-handoff-verification)

## Historical replay

The private backup is `RPS_Project_Archive/minimization_2026_12_05/` under the Windows user profile. The `workspace/` snapshot and `backup_manifest.json` preserve the pre-minimization tree. The `documentation_before_consolidation/` folder holds the 12 detailed Markdown files and their SHA-256 manifest. Read their commands in the original layout and verify restored files against the recorded hashes.

| Replay | Restore from the archived workspace |
| --- | --- |
| Review authoring or old preprocessing checks | Matching source, notebooks and recorded outputs |
| Original Colab run | Matching `artifacts/training/<run>/source.zip`, sealed development ZIP and expected hashes |
| Registered comparison | GAP and translation exports, their input audits and source ZIPs. Use the retained development stage and frozen probes. |
| Audit all 28 comparison files | Full `artifacts/experiments/registered_comparison_01/` evidence directory |

Use a disposable copy for historical commands and write new results to a fresh directory. Keep the raw dataset, unfiltered manifests and per-image reserve evidence local and behind the applicable approval gate. [Implementation gates](03_implementation_plan.md#roadmap-and-gates)
