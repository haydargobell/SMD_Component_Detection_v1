# SMD Component Detection on Printed Circuit Boards — V1

**YOLO11s-based object detection of small surface-mount components on PCB images**

This repository documents the first version of an academic PCB component detection project developed at **Eskişehir Technical University, Department of Electrical and Electronics Engineering**. It contains the model checkpoints, Colab notebooks, training logs, held-out evaluation results, and controlled comparisons used in the V1 study.

> **Scope:** This repository describes the **six-class Roboflow Dataset Version 7 experiments**. It must not be confused with the separately prepared, later eight-class dataset release. No training or evaluation is performed merely by browsing this repository.

## Overview

The project detects six visually defined SMD/component categories:

| Class | Label |
| --- | --- |
| Capacitor | `Capacitor` |
| Integrated circuit | `IC` |
| Inductor / ferrite-bead-like component | `L_or_FB` |
| Passive component array | `Passive_Array` |
| Resistor array | `Res_Array` |
| Resistor | `Resistor` |

The workflow includes 640 × 640 PCB image patches, YOLO-format bounding-box annotations, transfer learning, patch-level evaluation, and a **SAHI-based full-board inference demonstration**.

## Final model — held-out test results

The selected V1 checkpoint is **YOLO11s fine-tuned on Dataset V7 from the project's V6 baseline checkpoint**. The historical training input size was **640 px**, even though an older run-directory name contains `960`.

| Metric | Final YOLO11s V7 |
| --- | ---: |
| Precision | **0.8814** |
| Recall | **0.8695** |
| mAP@0.5 | **0.9180** |
| mAP@0.75 | **0.6832** |
| mAP@0.5:0.95 | **0.6252** |

These are the reported **Ultralytics held-out test metrics** at 640 px (195 test patches; AP confidence floor 0.001; NMS IoU 0.70). They are not full-board SAHI benchmarks.

## Repository layout

```text
.
├── README.md
├── .gitignore
├── notebooks/
│   ├── SMD_MASTER_REPRO_DEMO_FINAL_2026.ipynb
│   ├── SMD_YOLO11_END_TO_END_FINAL_640.ipynb
│   └── SMD_YOLO11_V7_GITHUB_CLEAN.ipynb
├── models/
│   ├── final_v7/
│   │   ├── best.pt
│   │   ├── args.yaml
│   │   └── results.csv
│   └── final_v6/
│       ├── best.pt
│       ├── args.yaml
│       └── results.csv
├── experiments/
│   ├── yolo11n_comparison/
│   ├── learning_rate_comparison/
│   ├── fasterrcnn_comparison/
│   └── input_size_comparison/
└── evaluation/
    ├── advisor_evaluation/
    ├── fasterrcnn_confusion/
    └── input_size_confusion/
```

**Note:** This is the intended publication structure. Copy the relevant files from the archived V1 project into these locations before uploading the repository. The original unmodified notebooks and raw experiment archives remain in local archival storage.

## Notebooks

- **`SMD_MASTER_REPRO_DEMO_FINAL_2026.ipynb`** — combined Colab demonstration and evaluation workflow, with optional training experiments. This notebook includes a Roboflow V7 dataset setup and may request a private API key interactively. The training switches are disabled by default.
- **`SMD_YOLO11_END_TO_END_FINAL_640.ipynb`** — Google Drive-based final evaluation and full-board inference workflow. Its training switch is disabled by default; paths may need to be adapted to your own Drive.
- **`SMD_YOLO11_V7_GITHUB_CLEAN.ipynb`** — historical V7 training notebook with stored notebook outputs removed for GitHub. **Its training cells are not all guarded by a safety switch. Do not select “Run all” unless you deliberately intend to reproduce training.** Code cells have not been re-executed in preparation for this repository.

### Using the trained detector

1. Open the relevant inference/demo notebook in **Google Colab**.
2. Enable a GPU runtime if available.
3. Use the **already trained** checkpoint from `models/final_v7/best.pt`. Where the notebook prompts for a `.pt` file, upload this file.
4. Upload your own PCB image in the notebook's image-upload section.
5. For large, full-board images, use the **SAHI** inference section.

The accompanying V1 reproducibility pack also describes a separate `SMD_SUP_PACK_NO_DRIVE_COLAB.ipynb` notebook for **model-only inference without Google Drive or a dataset**. If that notebook is added to this repository, document it here separately after reviewing its content. The included evaluation notebooks may require the V7 dataset for their full workflows.

## Dataset and reproducibility

- Training dataset: the project's **Roboflow Version 7**, with **six classes**.
- The historical notebook documents an expected split of **4,041 training**, **389 validation**, and **195 test** patches after preprocessing/augmentation; these are historical notebook counts, not a new independent dataset audit.
- The source dataset export is **not included** in this GitHub repository.
- To reproduce the two-stage historical training exactly, both Dataset V6 and V7, plus the V6 baseline checkpoint, are required.
- Notebook executions may depend on Google Colab, Roboflow permissions, installed package versions, and paths specific to the original experiment environment.

**Historical training sequence:**

```text
YOLO11s pretrained weights + Dataset V6
                 ↓
           V6 baseline model
                 ↓
       Fine-tuning on Dataset V7
                 ↓
          Selected V7 best.pt
```

## Comparative experiments

### YOLO11n versus YOLO11s (Ultralytics evaluation)

| Model | mAP@0.5 | mAP@0.5:0.95 | Parameters |
| --- | ---: | ---: | ---: |
| YOLO11n controlled | 0.9180 | 0.6111 | 2.58 M |
| **YOLO11s selected final** | **0.9180** | **0.6252** | 9.42 M |

The smaller YOLO11n model is substantially lighter, whereas the selected YOLO11s checkpoint attains higher mAP@0.5:0.95 on this test set.

### YOLO11s initial learning rate comparison

| Initial learning rate | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: |
| **0.0005 — selected final** | **0.9180** | **0.6252** |
| 0.0010 — tested variant | 0.8895 | 0.6158 |

Both variants were designed to begin from the same V6 baseline and use the same V7 dataset, with the initial learning rate as the intended experimental variable.

### Cross-family comparison: YOLO11s versus Faster R-CNN

The Faster R-CNN experiment used a **MobileNetV3-Large FPN** backbone. Results below were evaluated using a **common TorchMetrics/pycocotools backend**; they should **not** be mixed numerically with the Ultralytics results in the preceding tables.

| Model | Common-backend mAP@0.5 | Common-backend mAP@0.5:0.95 | Pipeline time/image |
| --- | ---: | ---: | ---: |
| **YOLO11s selected final** | **0.8754** | **0.6072** | **14.44 ms** |
| Faster R-CNN MobileNetV3-Large FPN | 0.8479 | 0.5060 | 15.18 ms |

This is a **practical cross-architecture comparison**, not a controlled one-variable ablation: architecture-specific training and post-processing differences remain.

### Input-size sensitivity and error analysis

- `experiments/input_size_comparison/` — inference input size versus accuracy and latency, including 512/640/768/960 px sensitivity results.
- `evaluation/advisor_evaluation/` — confusion matrices, class distribution, and image-level error analysis.
- `evaluation/fasterrcnn_confusion/` — Faster R-CNN held-out error/confusion diagnostics.
- `evaluation/input_size_confusion/` — YOLO11s error matrices at 640/768/960 px.

See the corresponding CSV, JSON, and figures for experimental details rather than relying on a single headline score.

## Full-board inference (qualitative demonstration)

The historical SAHI demo used **640 × 640 slices**, **20% overlap**, **confidence threshold 0.45**, and **class-aware suppression / IOS threshold 0.30**. Full-board visualizations are **qualitative examples**, not evidence of separately established full-board detection accuracy.

## Dependencies

The provided Colab notebooks install their own dependencies, including:

- `ultralytics==8.4.95`
- `roboflow`
- `sahi`
- `opencv-python-headless`
- `pyyaml`
- `pandas==2.2.2`

Additional PyTorch, TorchVision, TorchMetrics, and pycocotools dependencies are used by the comparison workflows. Package installation and training are **not** required simply to browse the archived experiment results.

## Data rights, privacy, and reuse

The original PCB photographs may have **different third-party copyrights and licenses**. This repository does not itself grant rights to the source photographs or to an external dataset export. Verify the rights and terms of any image source before redistribution.

Only public, reviewed files should be committed. **Do not upload** API keys, private Roboflow credentials, personal identifiers, unredacted student documents, or large raw datasets to this repository.

The license for the repository's own code and documentation should be selected only after confirming all contributors' permissions and the applicable dependencies' license requirements. No license is implied by publication on GitHub.

## Project context

Academic project: **EEM 413/414**, Eskişehir Technical University, Department of Electrical and Electronics Engineering. The project proposal lists the team members as **Haydar Göbel, Kaan Kılıç, Rümeysa Gül Dilak, and Yavuz Selim Güldemir**.

**Status:** V1 archived research implementation. The later V2 development and separately published eight-class dataset should be documented independently and must not be represented as the dataset used for the V1 test metrics.
