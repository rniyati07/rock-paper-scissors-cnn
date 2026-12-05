# Product requirements

## Purpose

Build a local classifier for one still photo of a hand showing Rock, Paper, or Scissors. The project teaches the full image-classification workflow, from validating source labels and preventing split leakage to comparing models and using the verified checkpoint through a CLI and a Gradio demo. Students should be able to explain the CNN’s layers, interpret loss curves and confusion matrices, and reconstruct a run from its recorded inputs.

## Scope

Use only DrGFreeman’s Rock–Paper–Scissors Images under CC BY-SA 4.0. Acquire and curate the data, explore its characteristics, freeze grouped splits, train a custom CNN from scratch in Colab, compare controlled changes, and evaluate the frozen selection locally. Support local still-image prediction. Alternate or synthetic training data, pretrained models, webcam recognition, localization, multiple gestures, cloud deployment, and advanced MLOps are outside scope.

The project delivers notebooks and shared Python modules, versioned configurations, a Pytest suite, dataset and split evidence, training histories, a verified .keras export and selection record, an evaluation report, and operating instructions. Use Python 3.13, TensorFlow/Keras, Jupyter, local VS Code, Colab, Git and GitHub. Track run settings and evidence in JSON, CSV and Markdown.

## Functional requirements

| ID | Requirement |
| --- | --- |
| FR-01 | Acquire the DrGFreeman dataset, record its provenance and license, validate image and label properties, and report how discrepancies and unusable files are handled. |
| FR-02 | Produce EDA showing image properties, class distribution, representative examples, and evidence of capture bias or repeated images. |
| FR-03 | Produce reproducible train, validation, and test assignments. Keep accepted duplicate groups and identifiable capture sessions within a single split, retain all three classes in each split, and record any deviations from the proposed proportions. |
| FR-04 | Apply equivalent deterministic image preprocessing across training, evaluation, and inference. Apply random augmentation only to training examples. |
| FR-05 | Train a custom CNN from scratch in Google Colab and record its configuration, learning curves, and validation results as the baseline. |
| FR-06 | Run and document controlled model-improvement experiments. Select the model using validation macro F1 and a recorded tie-breaking rule. |
| FR-07 | Export loadable `.keras` models and checkpoints with the class mapping, histories, configuration, and metadata required to reproduce or audit a run locally. |
| FR-08 | Evaluate the frozen selection on the reserved test set. Report accuracy, precision, recall, macro F1, per-class metrics, a confusion matrix, learning curves, misclassification analysis, and model efficiency. |
| FR-09 | Accept a supported image path through a local CLI and return the predicted label and score or an actionable error. |
| FR-10 | Accept a supported still image through a simple local Gradio interface and return the predicted label and score or an actionable error. |

## Non-functional requirements

| ID | Requirement |
| --- | --- |
| NFR-01 | **Reproducibility.** Record the code revision, dataset identity, split identity, seeds, configuration, and runtime versions for every reported run. |
| NFR-02 | **Maintainability.** Use shared Python modules for reusable behavior and notebooks for exploration, explanation, and analysis. Document the supported entry points. |
| NFR-03 | **Portability and resource use.** Verify that exported models load and run on a supported local CPU environment. Report parameter count, `.keras` file size, and measured single-image latency with the benchmark conditions. |
| NFR-04 | **Evidence integrity.** Keep the test split reserved for final evaluation. Qualify performance claims by the measured capture conditions and disclose residual leakage or domain-shift risks. |

## Input and output specifications

| Surface | Input | Output |
| --- | --- | --- |
| Dataset pipeline | Approved dataset archive containing labeled gesture photos | Validation and EDA reports, an image inventory, and versioned split assignments |
| Training and evaluation | Split assignments, deterministic preprocessing settings, and run configuration | Model and checkpoints, epoch history, validation comparison, and final test report |
| CLI and Gradio | One still PNG, JPG or JPEG containing a single Rock, Paper, or Scissors gesture, up to 10 MiB and 24 megapixels. | Top predicted label (`Rock`, `Paper`, or `Scissors`) and its score on a 0–1 scale, or an actionable error for an invalid input or unavailable model |

The prediction score is a model output. Its calibration has yet to be established. A valid photo outside the intended capture conditions can still receive a high score.

## Success and acceptance criteria

| ID | Check | Evidence |
| --- | --- | --- |
| AC-01 | Every discovered image is accounted for as included or excluded with a reason. Every included image has a valid class and exactly one split. All three classes appear in each split, and the audit finds zero overlap among file IDs, exact duplicates, and confirmed duplicate or session groups. | Validation report, split manifest, and leakage audit |
| AC-02 | The baseline and at least one controlled comparison have saved settings, histories, and validation macro F1. The selection record identifies the winner using validation evidence only. | Run bundles and comparison report |
| AC-03 | The frozen candidate has a complete final test report with all required predictive metrics, class support, diagnostic plots, an error analysis, and measured efficiency. | Evaluation report and artifact identity |
| AC-04 | The Colab export loads on the supported local CPU setup. The CLI and Gradio produce the same label and agree within a documented score tolerance for the same supported image and bundle. Each returns a clear error for invalid input. | Pytest and interface smoke-check results |
| AC-05 | A reviewer can identify the code and data used for a reported run and explain the split, baseline, selected change, and limits on generalization from the delivered materials. | Run metadata, notebooks, and documentation |

The owner approved the numerical targets before the reserved evaluation. The measured outcome and both missed quality targets are recorded with the evaluation. [Approved targets](04_evaluation_report.md#approved-targets)

## Risks and limits

The source contains limited backgrounds, lighting and hands. Grouping reduces leakage from known repeats, while missing session metadata leaves some dependence possible. The project supports conclusions about the measured split and one training seed. Keep comparisons small, preserve interrupted attempts, and recheck runtime compatibility before adopting dependency changes.

[Technical requirements](02_technical_requirements.md) · [Implementation plan](03_implementation_plan.md) · [Evaluation report](04_evaluation_report.md) · [User guide](05_user_guide.md)
