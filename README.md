# Self-Pruning Neural Network (Tredence Case Study)

This project implements a **self-pruning neural network** using PyTorch where each weight is controlled by a learnable gate.

## Key Idea

Each weight is multiplied by a gate value:

weight_pruned = weight × sigmoid(gate_score)

An L1 penalty is applied on gate values to encourage sparsity.

Total Loss = CrossEntropyLoss + λ × SparsityLoss

## Dataset

CIFAR-10  
- 50,000 training images  
- 10,000 test images  
- 10 classes

## Model Architecture

CNN:

Conv(3→6) → MaxPool  
Conv(6→16) → MaxPool  
Flatten  
PrunableLinear(400→120)  
PrunableLinear(120→84)  
PrunableLinear(84→10)

## Experiments

| Lambda | Accuracy | Sparsity |
|------|------|------|
| 0.001 | 55.87% | 79.14% |
| 0.01 | 47.75% | 98.26% |
| 0.05 | 44.70% | 99.70% |

Higher λ increases sparsity but reduces model accuracy.

## Gate Distribution

![Gate Distribution](gate_distribution.png)

## Environment

Python  
PyTorch  
Google Colab GPU
