<p align="center">
  <img src="assets/mva.jpg" alt="Université Paris-Saclay" height="70">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/ens-paris-saclay.jpg" alt="ENS Paris-Saclay" height="70">
  &nbsp;&nbsp;&nbsp;&nbsp;
</p>


<h1 align="center">Denoising Score Matching and Diffusion Models</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
</p>


## Overview

This project explores **denoising score matching** as a principled framework for learning the score function of a data distribution, and its connection to **diffusion-based generative models**.

Starting from the foundational work of Vincent (2011) and Song & Ermon (2019), we implement score-based generative models from scratch, study the noise conditioning that makes training tractable, and connect the learned score to the reverse diffusion process that enables high-quality sample generation.

---

## Objectives

- Implement denoising score matching (DSM) and understand why it is a consistent estimator of the true score
- Train a noise-conditioned score network (NCSN) on image data
- Sample from the learned distribution via Langevin dynamics
- Connect score matching to the DDPM framework (Ho et al., 2020)
- Analyze the effect of noise schedules on sample quality

---

## Background

Score-based generative models define generation as the problem of estimating $\nabla_x \log p(x)$, the gradient of the log data density. Rather than modeling $p(x)$ directly, we learn a network $s_\theta(x) \approx \nabla_x \log p(x)$ and use it to guide a Markov chain toward high-density regions.

**Denoising score matching** avoids the intractable score of the true data distribution by instead matching the score of a noise-perturbed distribution:

$$\mathcal{J}_{\text{DSM}}(\theta) = \mathbb{E}_{x \sim p_\sigma(\tilde{x}|x) p(x)} \left[ \| s_\theta(\tilde{x}) - \nabla_{\tilde{x}} \log p_\sigma(\tilde{x}|x) \|^2 \right]$$

For Gaussian noise $p_\sigma(\tilde{x}|x) = \mathcal{N}(\tilde{x}; x, \sigma^2 I)$, the optimal score target simplifies to $(\tilde{x} - x)/\sigma^2$, making training fully tractable.

---

## Repository Structure

```
.
├── data/               # Dataset loading and preprocessing
├── models/             # Score network architectures
├── training/           # Training loop, loss functions
├── sampling/           # Langevin dynamics sampler
├── notebooks/          # Experiments and visualizations
├── configs/            # Hyperparameter configs
└── README.md
```

---

## References

- Vincent, P. (2011). A Connection Between Score Matching and Denoising Autoencoders. *Neural Computation*.
- Song, Y., & Ermon, S. (2019). Generative Modeling by Estimating Gradients of the Data Distribution. *NeurIPS 2019*.
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*.
- Song, Y., et al. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. *ICLR 2021*.

---

*MVA Course Project — November–December 2026*