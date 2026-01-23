# BaVE

BaVE (Batch-aware Variational Embedding) is a batch effect correction method for microbiome count data.

Core design:
- Unsupervised correction (no phenotype labels required)
- Nonlinear latent representation learning (VAE)
- Compositional-aware decoding: composition on simplex + library-size offset
- Sparse count-aware likelihood (ZINB)
- Adversarial batch invariance (GRL-based discriminator)

## Installation

### From source
```bash
git clone https://github.com/<YOUR_ORG_OR_USER>/bave
cd bave
pip install -e .
