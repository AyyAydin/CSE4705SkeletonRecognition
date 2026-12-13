# Self-Supervised Contrastive Learning for Skeleton-Based Human Motion Recognition

## CSE 4705 — Artificial Intelligence
University of Connecticut | Fall 2026

### Team Members
- Nithin Devanaboyina
- Abdul Chowdhury
- Aydin Chowdhury
- Mihir Kulkarni

## Project Overview

This project investigates whether contrastive learning can improve skeleton-based human action recognition when labeled training data is limited.

We compare conventional supervised learning with three contrastive learning approaches using a Spatial-Temporal Graph Convolutional Network (ST-GCN) backbone.

Our primary research objective is to evaluate the effectiveness of contrastive pretraining under different levels of label availability: 1%, 10%, and 100%.

## Learning Methods

| Method | Description |
|---|---|
| ST-GCN | Conventional supervised learning using labeled skeleton sequences |
| SimCLR | Self-supervised contrastive learning using augmented motion sequences |
| MoCo | Momentum contrastive learning using a memory queue and momentum encoder |
| SupCon | Supervised contrastive learning using class-aware representations |

## Datasets

| Dataset | Original Samples | Action Classes | Joints |
|---|---:|---:|---:|
| UTD-MHAD | 861 | 27 | 20 |
| NTU RGB+D 60 | 56,880 | 60 | 25 |
| NTU RGB+D 120 | 114,480 | 120 | 25 |

All experiments use subject-disjoint evaluation to measure generalization to previously unseen individuals.

### Dataset Downloads

UTD-MHAD:
- https://personal.utdallas.edu/~kehtar/UTD-MHAD.html

NTU RGB+D:
- https://github.com/shahroudy/NTURGB-D

Preprocessed NTU skeleton datasets from OpenMMLab:
- [NTU RGB+D 60](https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu60_3d.pkl)
- [NTU RGB+D 120](https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu120_3d.pkl)

The NTU dataset files are not included in this repository due to their size. Download them separately and follow the original dataset usage terms.

Place the downloaded files in:

    data/ntu/ntu60_3d.pkl
    data/ntu/ntu120_3d.pkl

The pickle files should only be loaded from trusted sources.

## Methodology

Our experimental pipeline consists of:

1. Skeleton data preprocessing and normalization.
2. Temporal resampling to 64 frames.
3. Subject-disjoint training, validation, and testing splits.
4. Motion augmentation.
5. ST-GCN feature extraction.
6. Supervised or contrastive training.
7. Classification and performance evaluation.

### Motion Augmentations

- Temporal cropping
- Random rotation
- Coordinate jittering
- Joint masking

### Evaluation Metrics

- Top-1 classification accuracy
- Macro-F1 score
- Confusion matrices
- Label efficiency
- Augmentation ablation analysis

## Experimental Results

### UTD-MHAD Test Accuracy

| Model | 1% Labels | 10% Labels | 100% Labels |
|---|---:|---:|---:|
| ST-GCN | 6.51% | 15.35% | 79.30% |
| SimCLR | 8.14% | 23.26% | 78.14% |
| MoCo | 6.98% | 14.42% | 69.53% |
| SupCon | **10.00%** | **24.19%** | **84.88%** |

### UTD-MHAD Macro-F1

| Model | 1% Labels | 10% Labels | 100% Labels |
|---|---:|---:|---:|
| ST-GCN | 0.0190 | 0.0734 | 0.7777 |
| SimCLR | 0.0217 | 0.1427 | 0.7540 |
| MoCo | 0.0110 | 0.0677 | 0.6685 |
| SupCon | **0.0223** | **0.1659** | **0.8404** |

### NTU RGB+D 60 Test Accuracy

| Model | 1% Labels | 10% Labels | 100% Labels |
|---|---:|---:|---:|
| ST-GCN | 15.02% | 49.45% | **72.37%** |
| SimCLR | **23.77%** | **55.75%** | 71.66% |

### NTU RGB+D 120 Test Accuracy

| Model | 1% Labels | 10% Labels | 100% Labels |
|---|---:|---:|---:|
| ST-GCN | 6.94% | 33.60% | 58.55% |
| SimCLR | **11.61%** | **39.09%** | **59.89%** |

### Augmentation Ablation Study

SimCLR evaluated on UTD-MHAD using 10% of the training labels.

| Configuration | Test Accuracy |
|---|---:|
| All augmentations | **23.26%** |
| Without random rotation | 22.09% |
| Without coordinate jittering | 20.93% |
| Without temporal cropping | 17.91% |
| Without joint masking | 17.91% |

## Key Findings

- SimCLR outperformed supervised ST-GCN in all six limited-label configurations across the three datasets.
- The largest observed SimCLR improvement was 8.75 percentage points on NTU 60 with 1% labels.
- SupCon achieved the highest UTD-MHAD accuracy of 84.88%, with a Macro-F1 score of 0.8404.
- Removing temporal cropping or joint masking produced the largest observed decreases in the augmentation ablation study.
- Contrastive pretraining was most consistently beneficial when labeled training data was limited.
- With 100% labels, SimCLR did not consistently outperform supervised learning.

## Installation

Clone the repository:

```bash
git clone https://github.com/AyyAydin/CSE4705SkeletonRecognition.git
cd CSE4705SkeletonRecognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install the appropriate CUDA-enabled PyTorch distribution from https://pytorch.org/get-started/locally/.

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Running Experiments

### UTD-MHAD

Train all four learning methods and perform augmentation ablations:

```bash
python src/run_experiments.py --dataset utd --epochs 30 --classifier-epochs 30 --ablation
```

### NTU RGB+D 60

```bash
python src/run_experiments.py --dataset ntu60 --trust-pickle --epochs 30 --classifier-epochs 30 --methods supervised simclr --batch-size 32 --output results/ntu60_full
```

### NTU RGB+D 120

```bash
python src/run_experiments.py --dataset ntu120 --trust-pickle --epochs 30 --classifier-epochs 30 --methods supervised simclr --batch-size 32 --output results/ntu120_full
```

The final experiments were conducted using an NVIDIA GeForce RTX 4070.

## Generating Visualizations

```bash
python src/plot_experiments.py --results results/expanded
python src/plot_experiments.py --results results/ntu60_full
python src/plot_experiments.py --results results/ntu120_full
```

## Interactive Demonstration

The project includes an interactive demonstration for visualizing skeleton sequences and comparing trained model predictions.

```bash
python src/demo_compare.py --dataset utd
```

The demonstration requires the corresponding dataset and trained model checkpoints.

## Repository Structure

    CSE4705SkeletonRecognition/
    ├── data/
    │   ├── processed/
    │   └── ntu/
    ├── src/
    │   ├── augmentations.py
    │   ├── multidata.py
    │   ├── stgcn.py
    │   ├── simclr.py
    │   ├── train_simclr.py
    │   ├── run_experiments.py
    │   ├── evaluate.py
    │   ├── plot_experiments.py
    │   └── demo_compare.py
    ├── results/
    │   ├── expanded/
    │   ├── ntu60_full/
    │   └── ntu120_full/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Limitations

- Experiments were conducted using a single random seed.
- MoCo and SupCon were evaluated only on UTD-MHAD.
- Extreme label scarcity limits the number of action classes represented during supervised training.
- Additional hyperparameter tuning and repeated experiments are needed to establish statistical significance.
- Our implementation uses a lightweight ST-GCN backbone rather than attempting to reproduce state-of-the-art benchmark architectures.

## Conclusion

Our experimental results support the hypothesis that contrastive pretraining can improve skeleton-based human action recognition when labeled data is scarce.

SimCLR demonstrated consistent observed improvements in limited-label settings across all three datasets, while SupCon achieved the strongest overall performance on UTD-MHAD.

These findings highlight the potential of contrastive representation learning to reduce dependence on labeled motion data.

## References

1. Yan, Xiong, and Lin (2018). Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI.
2. Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. ICML.
3. He et al. (2020). Momentum Contrast for Unsupervised Visual Representation Learning. CVPR.
4. Khosla et al. (2020). Supervised Contrastive Learning. NeurIPS.
5. Shahroudy et al. (2016). NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis. CVPR.
6. Liu et al. (2020). NTU RGB+D 120: A Large-Scale Benchmark for 3D Human Activity Understanding. IEEE TPAMI.
7. Chen, Jafari, and Kehtarnavaz (2015). UTD-MHAD: A Multimodal Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor. IEEE ICIP.

## Acknowledgments

This project was completed as part of CSE 4705 Artificial Intelligence at the University of Connecticut under the instruction of Professor Suining He.
