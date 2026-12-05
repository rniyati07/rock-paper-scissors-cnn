# Notebook reading order

Use Python 3.13. Select **Python 3.13 (RPS CNN)** for local notebooks. The [owner runbook](../docs/05_user_guide.md) gives the inputs, environment and checks for each phase.

| Order | Notebook | Environment | What to learn |
| --- | --- | --- | --- |
| 1 | [Learn image basics](00_image_basics.ipynb) | Windows | Read and normalize RGB pixels, add a batch dimension, and compute a forward pass and loss. |
| 2 | [Check the Colab environment](01_environment_verification.ipynb) | Colab | Check package versions, GPU visibility and a portable model reload. |
| 3 | [Explore the dataset](02_exploratory_data_analysis.ipynb) | Windows | Inspect image statistics, possible shortcuts, labels and duplicate groups. |
| 4 | [Preview preprocessing](03_data_preprocessing.ipynb) | Windows | Compare training image sizes and the visual effect of each augmentation. |
| 5 | [Train the baseline](04_baseline_training.ipynb) | Colab | Train the registered CNN and choose a checkpoint using full-validation macro F1. |
| 6 | [Analyze validation results](05_validation_analysis.ipynb) | Windows | Replay validation, inspect mistakes and derive hypotheses. |
| 7 | [Train controlled variants](06_model_experiments.ipynb) | Colab | Compare the registered GAP and translation variants under matched controls. |
| 8 | [Review final evaluation](07_final_evaluation.ipynb) | Windows | Read the archived evidence. The opt-in held-out execution cell requires separate authorization. |

The numbers show the order of the learning workflow. Preprocessing illustrations from the approved review remain in the local Phase 4 evidence. [Artifact index](../docs/05_user_guide.md#inference-prerequisites)
