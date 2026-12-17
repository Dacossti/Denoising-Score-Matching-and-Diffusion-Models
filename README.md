<p align="center">
  <img src="poster/source/logos/mva.png" alt="MVA" height="70">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="poster/source/logos/ens.png" alt="ENS Paris-Saclay" height="70">
</p>

<h1 align="center">Denoising Score Matching and Diffusion Models</h1>

<p align="center"><b>What is learned from finite data, and where it fails?</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

Course project for *Introduction to Probabilistic Graphical Models and Deep Generative Models*, Master MVA, ENS Paris-Saclay, 2026.

**Stave Icnel Dany Osias · Yaroslav Kudrevych · Ayoub Elmoussaoui**

<p align="center">
  <a href="poster/poster.pdf"><img src="poster/poster.png" width="700"></a>
</p>

## What we did

Score-based generative models learn the *score* $\nabla_x \log p(x)$ of a data distribution and generate samples with Langevin dynamics. Denoising score matching (DSM, Vincent 2011) learns this score without knowing $p$, by training a network to denoise corrupted samples. Song & Ermon (2019) train one network over many noise levels and sample with annealed Langevin dynamics.

The papers judge these methods by their samples. We wanted to look at what DSM actually learns, so we ran experiments where the true score is known in closed form (Gaussian mixtures in 2D), then checked one question on small images (8×8 handwritten digits). We then took the DDPM model of Ho et al. (2020) as it is and tested three of its claims on the same data.

## Main observations

1. **On finite data, the exact minimiser of the DSM loss is the score of a Gaussian kernel density estimate.** The noise level $\sigma$ plays the role of a bandwidth, with a bias/variance trade-off, and at small $\sigma$ this minimiser memorises the training points.
2. **Trained networks do not reach this minimiser.** With $10^4$ points they are 5.7 times more accurate against the true score at the best $\sigma$, which is consistent with their better generalisation.
3. **Score errors concentrate where data is rare**: about 1 250 times larger in empty regions than in dense ones at $\sigma = 0.05$.
4. **A perfect score is not enough.** With the exact score and a fixed budget, plain Langevin dynamics gets the mixture weights wrong (about 50/50 whatever the true weights); with 5 or more noise levels the error falls from 0.28 to 0.02.
5. **One noise-conditional network** is as accurate as 9 networks trained at one noise level each, and gives a near Bayes-optimal denoiser through Tweedie's formula, which is the link with DDPM.
6. **On digits, the network creates new images while the exact minimiser only copies training images**, yet a classifier-based Fréchet distance prefers the copies: sample-quality metrics need a memorisation check.
7. **DDPM's simplified loss is a reweighted variational bound.** It moves weight from fine details (9% instead of 41% on $\sigma < 0.3$) to the noise levels where a digit's class is decided. Trained as in Ho et al., the bound wins on neither likelihood nor samples, because of gradient noise; drawing $t$ in proportion to its weights fixes this.
8. **The held-out bound detects the memorisation that the Fréchet distance misses**: it rejects the KDE's copies by a factor of about 45.

**Limitations.** Low-dimensional data, MLP networks, 2 seeds for the noise-level sweep, and a classifier-based Fréchet distance instead of FID.

## Repository

```
.
├── dsm_project.ipynb     # all experiments, with outputs and comments
├── results/              # cached results, so the notebook re-runs in seconds
├── poster/
│   ├── poster.pdf        # A0 poster
│   ├── poster.png        # preview image
│   └── source/           # LaTeX source (XeLaTeX), figures and logos
└── requirements.txt
```

## Running the notebook

```bash
pip install -r requirements.txt
jupyter notebook dsm_project.ipynb
```

Everything runs on a laptop CPU. With the cached `results/` folder the notebook runs in a few seconds; delete that folder to recompute everything from scratch (about 15 to 20 minutes). Figures are saved to `figures/`.


## References

1. P. Vincent. A connection between score matching and denoising autoencoders. *Neural Computation*, 2011.
2. Y. Song, S. Ermon. Generative modeling by estimating gradients of the data distribution. *NeurIPS*, 2019.
3. J. Ho, A. Jain, P. Abbeel. Denoising diffusion probabilistic models. *NeurIPS*, 2020.
4. Y. Song et al. Score-based generative modeling through stochastic differential equations. *ICLR*, 2021.
5. B. Efron. Tweedie's formula and selection bias. *JASA*, 2011.