# Inverse Learning with Belief State Representations for Driver Distraction Detection

A two-stage deep learning framework that combines world model learning with imitation learning (Behavioral Cloning and Inverse Q-Learning) to understand and predict safe vs. dangerous driving behavior from visual observations.

## Overview

This project implements an approach to learning interpretable reward functions for driver safety by:

1. **Phase 1 (Belief Learning)**: Training a recurrent world model (GRU + ICM) to learn compressed belief state representations from image sequences and driver actions. This work is based on the paper: Curiosity-Driven Learning (Pathak et al., 2017) [1]
2. **Phase 2 (Imitation Learning)**: Two alternative approaches operating on learned belief states:
   - **Behavioral Cloning (BC)**: Direct supervised learning to predict expert actions from belief states. This work is based on the paper: Behavioral Cloning (Pomerleau, 1991) [2]
   - **Inverse Q-Learning (IQL)**: Extract interpretable reward functions that explain expert behavior through Q-value learning. This work is based on the papers: IQ-Learn (Garg et al., 2021) and Soft Q-Learning (Haarnoja et al., 2017) [3]

## Key Features

- **POMDP Framework**: Handles partial observability in driving scenarios using GRU-based belief states
- **Curiosity-Driven Learning**: Inverse and forward dynamics models for representation learning
- **Imitation Approaches**: 
  - BC for direct action prediction (baseline)
  - IQL for interpretable reward extraction (advanced)

## Architecture
```
Input: Image Sequence (224x224 grayscale) + Actions
       ↓
[Phase 1: Recurrent ICM]
  - UniverseHead (CNN encoder)
  - ActionEncoder (embedding)
  - GRU (belief state generation)
  - Decoder + Inverse/Forward dynamics heads
       ↓
Belief States h_t (512-dim)
       ↓
[Phase 2a: Behavioral Cloning]     [Phase 2b: IQ-Learn]
  - Policy network: h_t → π(a|h)     - Q-Network: h_t → Q(h,a)
  - Cross-entropy loss                - Soft value: V(h) = α log Σ exp(Q/α)
  - Direct action prediction          - Advantage loss + χ² regularization
       ↓                                    ↓
Output: Action predictions         Output: Learned rewards + predictions
```

## Requirements
```
torch>=2.0.0
numpy
matplotlib
seaborn
scikit-learn
scipy
```

## Dataset Structure

Expects `.npz` files with:
- `frames_list`: List of image sequences (T, H, W, C)
- `act`: List of action sequences (T,) with values {0: safe, 1: dangerous}
- `groundTruth`: List of distraction labels (T,) with values {0: non-distracted, 1: distracted}


## Key Results

### Behavioral Cloning
- **Baseline Performance**: Direct action prediction accuracy
- **Advantages**: Fast training, simple implementation
- **Limitations**: No interpretable rewards, purely mimics expert actions

### Inverse Q-Learning
- **Success Case**: Model learns context-dependent Q-values that react to dangerous situations
  - Q-value gap varies from 0.5 to 0.7 based on belief state
  - Dynamic response during distraction events
- **Learned Reward Structure**: 
  - Non-distracted + Short glance: -0.40 (least penalized)
  - Non-distracted + Long glance: -1.05 (heavily penalized)
  - Distracted + Short glance: -0.54
  - Distracted + Long glance: -0.55 (most penalized)
  - Effect size (Cohen's d): 0.65 for action preference

## Acknowledgments

Based on:
- [Curiosity-driven Exploration by Self-supervised Prediction](https://proceedings.mlr.press/v70/pathak17a/pathak17a.pdf), Pathak et al., 2017
- [Efficient training of artificial neural networks for autonomous navigation](https://web.archive.org/web/20040218064949id_/http://www.mlr.ufl.edu:80/~nechyba/papers/alvinn.pdf) ,Pomerleau, 1991
- [Iq-learn: Inverse soft-q learning for imitation](https://proceedings.neurips.cc/paper/2021/file/210f760a89db30aa72ca258a3483cc7f-Paper.pdf) , Garg et al., 2021 and [Reinforcement Learning with Deep Energy-Based Policies](https://proceedings.mlr.press/v70/haarnoja17a/haarnoja17a.pdf), Haarnoja et al., 2017


