# Self-Pruning Neural Network with Learnable Gates (PyTorch)
### Tredence AI Engineering Internship Case Study

This project implements a **self-pruning neural network** in PyTorch where each weight is controlled by a **learnable gate**.  
During training, the network learns which connections are unnecessary and gradually **prunes them automatically**.

The goal is to demonstrate how **sparsity can be introduced during training** while maintaining classification performance.

---

# Key Idea

Each weight in the network has a corresponding **gate value**.

During the forward pass:

weight_pruned = weight × sigmoid(gate_score)

- If the gate approaches **0**, the connection effectively disappears.
- If the gate approaches **1**, the connection is preserved.

To encourage pruning, an **L1 sparsity penalty** is added to the loss function.

Total Loss:

Total Loss = CrossEntropyLoss + λ × SparsityLoss

Where:

- CrossEntropyLoss → classification loss
- SparsityLoss → L1 norm of gate values
- λ (lambda) → sparsity regularization coefficient

Increasing λ encourages more weights to be pruned.

---

# Dataset

CIFAR-10 dataset

- 60,000 images
- 10 classes
- 32 × 32 RGB images

Split:

- 50,000 training images
- 10,000 test images

---

# Model Architecture

The model is a simple convolutional neural network with **prunable fully-connected layers**.

Architecture:

Conv2D (3 → 6, kernel=5)  
MaxPool  
Conv2D (6 → 16, kernel=5)  
MaxPool  
Flatten  
PrunableLinear (400 → 120)  
PrunableLinear (120 → 84)  
PrunableLinear (84 → 10)

Only the **fully connected layers are prunable**.

---

# Experiments

We trained the model using different values of the sparsity coefficient **λ** to observe the trade-off between **accuracy and sparsity**.

| Lambda | Accuracy | Sparsity |
|------|------|------|
| 0.001 | 55.87% | 79.14% |
| 0.01 | 47.75% | 98.26% |
| 0.05 | 44.70% | 99.70% |

---

# Key Insight

The experiment demonstrates the expected **trade-off between model sparsity and classification accuracy**.

- Increasing λ forces more gate values toward zero.
- This removes more weights from the network.
- However, excessive pruning reduces model capacity and lowers accuracy.

Thus, selecting an appropriate λ allows balancing **model efficiency and predictive performance**.

---

# Gate Value Distribution

The histogram below shows the distribution of learned gate values after training.

![Gate Distribution](gate_distribution.png)

Most gate values move toward **zero**, meaning many weights were successfully pruned.

---

# Implementation Details

Framework: PyTorch  
Language: Python  
Platform: Google Colab (GPU)

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 128
- Epochs: 25
- Dataset augmentation: random crop + horizontal flip

---

# Repository Structure
