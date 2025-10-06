# VisionTransformer-Based-Classification---CIFAR-10

This repository implements a Vision Transformer (ViT) from scratch using PyTorch and trains it on the CIFAR-10 dataset. The model achieves a classification accuracy of 89.05%, demonstrating the strength of transformer-based architectures even on small-scale image datasets.

## Overview

The Vision Transformer (ViT) applies the Transformer architecture — originally designed for NLP — directly to image patches.
Instead of convolutions, it learns global image relationships through self-attention.

This notebook provides a fully self-contained implementation including:

- Patch embedding from images

- Transformer encoder (multi-head self-attention + MLP)

- Stochastic depth and residual connections

- Warmup cosine learning rate scheduling

- Mixed-precision training with torch.amp

This notebook provides a minimal yet complete implementation of ViT without relying on external model libraries such as timm.

## File Structure

```bash
├── q1.ipynb     # Complete implementation and training pipeline
└── README.md    # Project documentation
```

## Model Architecture

The ViT model defined here consists of:

| Component             | Description                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------ |
| **PatchEmbed**        | Splits 32×32 CIFAR-10 images into 4×4 patches and embeds them via a Conv2D projection.           |
| **Attention**         | Multi-head self-attention mechanism with 6 heads.                                                |
| **MLP**               | Two-layer feed-forward network with GELU activation and dropout.                                 |
| **Block**             | A standard ViT encoder block with LayerNorm, MHSA, and MLP + residuals.                          |
| **StochasticDepth**   | Randomly drops residual paths during training to regularize.                                     |
| **VisionTransformer** | Full model with 12 transformer blocks, CLS token, positional embedding, and classification head. |


## Implementation Details

| Parameter           | Value                                             |
| ------------------- | ------------------------------------------------- |
| **Dataset**         | CIFAR-10                                          |
| **Image Size**      | 32×32                                             |
| **Patch Size**      | 4×4                                               |
| **Embedding Dim**   | 384                                               |
| **Depth (Blocks)**  | 12                                                |
| **Num Heads**       | 6                                                 |
| **MLP Ratio**       | 4                                                 |
| **Drop Path Rate**  | 0.1                                               |
| **Optimizer**       | AdamW (lr = 3e-4, weight decay = 0.05)            |
| **Scheduler**       | Warmup + Cosine Annealing                         |
| **Loss Function**   | CrossEntropyLoss (label smoothing = 0.1)          |
| **Batch Size**      | 128                                               |
| **Training Epochs** | Up to 1000 (with early stopping, patience = 10)   |
| **Mixed Precision** | Enabled via `torch.amp.autocast` and `GradScaler` |

### Core Components

- PatchEmbed: Converts 32×32 RGB images into 4×4 non-overlapping patches and projects them into an embedding space.

- Attention: Implements multi-head self-attention from scratch.

- MLP: Feed-forward projection layer using GELU activation.

- Stochastic Depth: Adds regularization for deep ViT blocks.

- Block: One Transformer encoder block (Attention + MLP + LayerNorm).

- VisionTransformer: Combines all components with positional encoding and classification head.

### Training Strategy

- Optimizer: AdamW (lr=3e-4, weight_decay=0.05)

- Learning Rate Scheduler: Custom WarmupCosineLR

- Loss: CrossEntropy with label smoothing

- Batch Size: 128

- Early Stopping: 10 epochs patience

### Data Augmentation

- AutoAugment (CIFAR10 Policy)

- Random cropping, horizontal flips, and normalization

## Results

| Metric              | Value                 |
| :------------------ | :-------------------- |
| Final Test Accuracy | **89.05%**            |
| Epoch (Early Stop)  | 86                    |


## Training Log (Excerpt)

```matlab
Epoch 80/1000 | Train Acc 87.05% | Test Acc 87.96%
Epoch 85/1000 | Train Acc 87.84% | Test Acc 88.72%
Epoch 86/1000 | Train Acc 87.92% | Test Acc 89.05%
Early stopping at epoch 96. Best accuracy: 89.05% (epoch 86)
```

## Project Structure

```scss
├── q1.ipynb
├── PatchEmbed()          # Image patch extraction and projection
├── Attention()           # Multi-head self-attention
├── MLP()                 # Feed-forward block
├── Block()               # Transformer encoder block
├── VisionTransformer()   # Full ViT model definition
├── WarmupCosineLR()      # Learning rate scheduler
├── get_loaders()         # CIFAR-10 data loaders
└── train()               # Training loop with AMP and early stopping
```

## Setup and Usage

### Clone the Repository

```bash
git clone https://github.com/<your-username>/vit-cifar10.git
cd vit-cifar10
```

### Install dependencies

```bash
pip install torch torchvision numpy
```

### Run the notebook

Open `q1.ipynb` in Jupyter or VSCode and execute all cells to start training.

## Key Takeaways

Vision Transformers can perform competitively even on small datasets like CIFAR-10.

Training stability improves with label smoothing, AdamW, and stochastic depth.

Custom schedulers (Warmup + Cosine) effectively stabilize early training phases.
