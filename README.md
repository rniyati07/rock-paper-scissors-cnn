# Rock–Paper–Scissors CNN

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21-FF6F00)
![Gradio 6.33](https://img.shields.io/badge/Gradio-6.33-F97316)

A custom TensorFlow/Keras CNN trained from scratch to classify one hand in a still image as **Rock**, **Paper**, or **Scissors**. The project follows the full workflow from finding duplicate images and preventing split leakage to comparing models and serving the frozen checkpoint through a Windows CLI and local Gradio app.

## Dataset and workflow

The approved inventory contains **2,188 PNG images** from DrGFreeman’s Rock–Paper–Scissors Images. It has 726 Rock, 712 Paper, and 750 Scissors images. The group-aware split has **1,531 train**, **329 validation**, and **328 held-out test** images. Colab received the training and validation files. [Dataset design](docs/02_technical_requirements.md#dataset-design) · [Inventory verification](docs/04_evaluation_report.md#data-and-environment-verification)

```mermaid
flowchart LR
    A["Validate images and group duplicates"] --> B["Freeze data splits"]
    B --> C["Colab: train and compare on validation"]
    C --> D["Freeze the selected checkpoint"]
    D --> E["Windows CPU: evaluate once on the held-out split"]
    E --> F["Use the same predictor in CLI and Gradio"]
```

## Model

The input is a **96 × 144 × 3** RGB tensor scaled to `[0, 1]`. Each 3 × 3 convolution uses ReLU and is followed by 2 × 2 max pooling. The final model has **176,859 trainable parameters**. [Model design](docs/02_technical_requirements.md#cnn-architecture-and-training)

```mermaid
flowchart LR
    A["96 × 144 × 3 RGB"] --> B["Conv 16 + pool"]
    B --> C["Conv 24 + pool"]
    C --> D["Conv 32 + pool"]
    D --> E["Flatten 12 × 18 × 32"]
    E --> F["Dense 24 + ReLU"]
    F --> G["Softmax: Rock, Paper, Scissors"]
```

## Results

The registered comparison selected the unaugmented `baseline-001` checkpoint at **epoch 12**. The training row comes from the epoch log. [Controlled comparisons](docs/04_evaluation_report.md#controlled-comparisons) · [Final report](docs/04_evaluation_report.md)

| Split | Images | Accuracy | Macro F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| Train (epoch 12) | 1,531 | 100.0000% | — | 0.005025 |
| Validation | 329 | 98.7842% | 0.987804 | 0.070386 |
| Held-out test | 328 | 96.3415% | 0.963545 | 0.229632 |

Both held-out quality floors of **0.97** were missed and the owner accepted the measured outcome. Ten of the 12 test errors were Rock or Scissors predicted as Paper. On the owner’s Intel Core i5-1335U, the fixed development benchmark measured **8.45 ms median** and **9.41 ms p95** per image after model loading. [Acceptance evidence](docs/04_evaluation_report.md#held-out-evaluation)

![Training and validation learning curves with the selected epoch marked](docs/assets/learning_curves.png)

<img src="docs/assets/test_confusion_matrix.png" width="440" alt="Held-out confusion matrix for Rock, Paper and Scissors">

## Run locally

Use 64-bit Python 3.13 and PowerShell from the repository root. Inference requires the verified export ZIP, selection, pre-test approval and completed evaluation record at the listed local paths. Obtain these through the project owner before running the commands. [Required local files](docs/05_user_guide.md#inference-prerequisites)

```powershell
py -3.13 -m venv .venv313
$py = '.\.venv313\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -B -m src.rps.inference 'C:\path\to\gesture.jpg' --json

# Optional local Gradio interface
& $py -m pip install -r requirements.txt -r requirements_ui.txt
& $py -B -m src.rps.app --port 7860
```

Open [the local demo](http://127.0.0.1:7860) and upload a PNG, JPG or JPEG up to 10 MiB and 24 megapixels. The app previews the image and shows the three scores. [Local setup and troubleshooting](docs/05_user_guide.md)

![Gradio classifies the archived validation fixture as Paper and displays all three scores](docs/assets/gradio_demo.png)

The demo uses an archived validation image by DrGFreeman under CC BY-SA 4.0. [Compact view](docs/assets/gradio_compact.png) · [Dataset license](https://creativecommons.org/licenses/by-sa/4.0/)

## Project guide

| Path | Purpose |
| --- | --- |
| [notebooks/](notebooks/index.md) | Guided exercises, Colab training and evaluation walkthroughs |
| [src/rps/](src/rps/) and [tests/](tests/) | 12 focused modules and seven test modules |
| [configs/](configs/) | Versioned data, model and experiment settings |
| [docs/](docs/) | [Product requirements](docs/01_product_requirements.md), [technical requirements](docs/02_technical_requirements.md), [implementation plan](docs/03_implementation_plan.md), [evaluation](docs/04_evaluation_report.md), and [user guide](docs/05_user_guide.md) |
| `data/dataset/drgfreeman_rps/kaggle_release_01/` | Ignored dataset, inventory, curation and grouped assignments |
| `artifacts/` | Ignored model export, development-stage data, and active verification evidence |

The runbook gives the local replay commands and identifies which historical exports and review files to restore from the private archive. [Reproduce the workflow](docs/05_user_guide.md) · [Final regression](docs/04_evaluation_report.md#final-minimized-regression)

## Limits and attribution

This is a single-seed, still-image study on data with limited lighting, framing and backgrounds. Softmax scores are uncalibrated. Broader capture conditions and a separate, prospectively defined evaluation would help measure real-world generalization. [Final report](docs/04_evaluation_report.md#held-out-evaluation)

The dataset is **Rock–Paper–Scissors Images** by **Julien de la Bruère-Terreault (DrGFreeman)** under **CC BY-SA 4.0**. A repository software license is pending owner approval. [Dataset](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors) · [Dataset license](https://creativecommons.org/licenses/by-sa/4.0/)

**CNN v1 is complete.** The project owner accepted TP-23 and formally closed Phase 11 and CNN v1 on December 5, 2026. The previously accepted held-out accuracy and macro F1 misses remain part of the final record. [Final acceptance](docs/04_evaluation_report.md#final-acceptance) · [Requirements traceability](docs/03_implementation_plan.md#handoff-traceability)
