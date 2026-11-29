# BaVE: Batch-aware Variational Embedding for Microbiome Data Integration

BaVE is a microbiome-specific bioinformatics framework designed to address the fundamental statistical, biological and technical complexities of microbiome sequencing data through batch-aware variational modelling and deep learning.

The framework aims to jointly account for compositionality, sparsity, zero inflation, overdispersion, high dimensionality, phylogenetic relationships, taxonomic hierarchical dependencies and technical batch effects. By learning biologically informative latent representations, BaVE seeks to minimise unwanted technical variation while preserving genuine biological heterogeneity and accounting for relevant biological covariates.

Designed for both 16S rRNA amplicon sequencing and shotgun metagenomic datasets, BaVE aims to facilitate robust, scalable and reproducible microbiome data integration across heterogeneous studies, sequencing platforms and experimental conditions without requiring external spike-in controls.

## Key objectives

- Microbiome-specific probabilistic modelling.
- Batch-aware variational representation learning.
- Compositionality-aware abundance modelling.
- Accommodation of sparsity, zero inflation and overdispersion.
- Incorporation of phylogenetic and taxonomic hierarchical relationships.
- Preservation of biologically meaningful variation.
- Covariate-aware batch correction and data integration.
- Reproducible and scalable computational analysis.
- Compatibility with amplicon sequencing and shotgun metagenomic data.

## Development status

BaVE is currently under active development, with ongoing methodological refinement, implementation and benchmarking against existing microbiome data integration and batch correction approaches.

## Key Features

### 1. Realistic Microbiome Modeling

BaVE is built on a Zero-Inflated Negative Binomial (ZINB) generative model, enabling it to faithfully capture the sparsity and overdispersion inherent in microbiome count data.

### 2. Dual Batch Control Mechanism

BaVE suppresses batch effects using two complementary strategies:

#### A. Structural Conditioning
Batch information is explicitly injected into both the encoder and decoder, allowing the model to account for batch during inference and generation.

#### B. Adversarial De-biasing
A dedicated batch classifier with gradient reversal forces the latent space to discard batch-discriminative signals, promoting batch-invariant representations.

### 3. Sequencing Depth Awareness

BaVE includes an explicit library-size (sequencing depth) offset in the decoder, preventing latent embeddings from being confounded by technical depth variation.

### 4. Covariate-aware Learning

BaVE natively integrates key host variables, including age, BMI, and antibiotic usage — directly into both inference and generation, enabling biologically informed representation learning.

### 5. Embeddings as the Primary Output

Rather than producing batch-corrected abundance tables, BaVE outputs batch-robust sample embeddings, making it ideal for 
- **Cross-study clustering**,
- **Ordination and visualization**,
- **Phenotype prediction**, 
- **Integration across cohorts and protocols**

### 6. Full Reproducibility by Design

All training and inference workflows are controlled through YAML-based configuration, ensuring complete reproducibility and transparent experimental tracking.

BaVE explicitly models:
	•	Zero inflation and overdispersion via a ZINB likelihood
	•	Batch effects through both conditioning and adversarial learning
	•	Sequencing depth via an explicit size-factor offset
	•	Host covariates (e.g., age, BMI, antibiotic usage) in both encoder and decoder

BaVE produces batch-robust sample embeddings rather than corrected abundance tables. It is therefore intended for representation learning and integration, not feature-level batch correction or differential abundance testing.

## Why BaVE?

1.	Handles batch effects during representation learning, not after, ensuring inherently robust embeddings
2.	Aligns model structure with microbiome data properties, including sparsity, overdispersion, and depth variation
3.	Produces batch-invariant latent representations suitable for cross-study integration and machine learning
4.	Actively suppresses technical signals rather than merely shifting or rescaling them
5.	Integrates biological covariates directly into learning, preserving meaningful variation while removing confounding
6.	Designed for reproducibility, scalability, and downstream analytical flexibility

## When to Use BaVE

### Use BaVE when:
1.	integrating microbiome datasets across studies/platforms
2.	building predictive models robust to batch
3.	learning embeddings for large-scale microbiome ML

### Do not use BaVE when:
1.  your goal is taxon-level inference
2. 	differential abundance is the primary outcome
3.	sample size is extremely small (<150)

## Input Data Requirements

BaVE requires two primary input files: a raw count matrix (counts.tsv) and a sample metadata table (metadata.tsv). Together, these define the microbiome composition, technical batch structure, and biological covariates necessary for batch-aware representation learning.

### 1. counts.tsv — Microbiome Count Matrix

The file counts.tsv must be provided as a tab-separated table in which rows correspond to taxa or features and columns correspond to samples, with each cell containing a non-negative integer representing the raw sequencing count of a given taxon in a given sample. This format allows BaVE to operate directly on untransformed count data, enabling explicit modeling of sparsity, overdispersion, and sequencing depth through its ZINB generative framework.

Example:

```tsv
        sample1 sample2 sample3
TaxonA      10       0       5
TaxonB       0      12       1
...
```
### 2. metadata.tsv — Sample Annotations and Covariates

The file metadata.tsv must be a tab-separated table where each row corresponds to a sample and columns contain batch labels, biological covariates, and optional phenotype information. This file provides the contextual information required for BaVE’s dual batch handling and covariate-aware inference.

Example:

```tsv
sample_id   batch   age   BMI   antibiotics   phenotype
sample1     A       45    23.1  0             control
sample2     B       50    28.4  1             case
...
```

## Quickstart

### 1. Validate inputs

```bash
bave validate --counts data/example/counts.tsv --metadata data/example/metadata.tsv
```

### 2. Train BaVE

```bash
bave train --config configs/default.yaml
```
Artifacts written to:

```text
runs/example/
  model.pt
  embeddings.tsv
  features_kept.txt
  batch_levels.txt
  covariate_stats.json
  train_history.json
  run_card.json
```

### 3. Export embeddings

```bash
bave export --config configs/default.yaml
```

### 4. Run QC diagnostics

```bash
bave qc --config configs/default.yaml
```

Generates:
-	PCA plots colored by batch and phenotype
-	Depth leakage diagnostics
-	Batch predictability tests

Configuration (YAML)

All runs are controlled via YAML files.

Key sections:

```yaml
preprocessing:
  min_total_count_per_feature: 20
  min_prevalence_fraction: 0.02
  size_factor_method: median_ratio

model:
  latent_dim: 16
  hidden_dim: 256
  batch_embedding_dim: 8
  adversary_hidden_dim: 128

training:
  epochs: 250
  batch_size: 128
  kl_weight: 1.0
  adv_weight: 1.0
  kl_warmup_epochs: 25
  adv_warmup_epochs: 25
```
Each experiment should preserve its config file for reproducibility.

## Output

BaVE produces:

### 1. embeddings.tsv

Tab-separated latent representation:
```tsv
        z1      z2      z3  ...
sample1  0.15   -1.23   0.44
sample2 -0.87    0.31  -0.55
...
```
These embeddings are suitable for:
-	clustering
-	ordination (PCA/UMAP)
-	machine learning
-	cross-cohort integration


## Installation

### From source
```bash
git clone https://github.com/KarwaiHong/bave
cd bave
pip install -e .
```

## License

BaVE is released under the Apache-2.0 License.

## Contact and Contributions

Maintained by:

**Dr. Hong Kar Wai**

**Jeffrey Cheah School of Medicine and Health Sciences, Monash University Malaysia**

**Email: hong.karwai@monash.edu**

