# Balancing Privacy and Utility in Synthetic Genotype Data Generation by Adaptive Optimization

**Mohamed Sabri Hafidi¹, Anton Dignös¹, Johann Gamper¹, and Ozan Kahramanoğulları¹**

¹ Free University of Bozen-Bolzano, Bolzano, Italy
`{hmohamedsabri, anton.dignoes, johann.gamper, okahramanogullari}@unibz.it`

---

## Abstract

Genetic data is highly sensitive. Consequently, collaborative processing pipelines require robust privacy-preserving strategies. To this end, we introduce an adaptive framework for synthesizing genotype data that balances utility and privacy guarantees. The framework incorporates a feedback-driven adaptive model tuning mechanism with a state-persistent rollback strategy. Our methodology manages the generative process by iteratively refining synthetic outputs using utility metrics and privacy constraints, preventing model divergence while preserving multivariate correlations. We evaluate the framework by benchmarking three generative paradigms: a statistical frequency-based approach, a shuffling-based reconfiguration, and a Wasserstein generative adversarial network. Privacy risk is quantified through membership inference attacks, while data utility is assessed via the preservation of linkage disequilibrium patterns and minor allele frequency distributions. Our results show that the methodology preserves complex genomic structures while maintaining a quantified privacy trade-off. Overall, our framework provides a model-agnostic solution and its implementation for secure genomic data dissemination.

**Keywords:** Genomic Privacy · Synthetic Data · GWAS · WGAN-GP · Membership Inference Attack.

---

## 1 Introduction

The rapid advancement of genomic technologies has transformed our understanding of human biology and disease. Genomic data holds immense potential for personalized medicine, drug discovery, and population-scale research. Yet its uniquely identifying nature—which can reveal sensitive information about individuals and their relatives—raises profound ethical and privacy concerns [14, 7]. The central challenge is to enable scientific progress by facilitating the sharing of data among interested parties while protecting individual privacy.

This tension is particularly acute in large-scale genomic data management. Population-level repositories are essential for benchmarking algorithms and conducting statistical analyses. Still, the regulatory frameworks, such as the GDPR [11] and HIPAA [25], heavily restrict the sharing of raw Variant Call Format (VCF) files. These regulations classify genotypes as sensitive personal data, creating a fundamental trade-off: researchers must preserve the utility of complex multivariate genomic structures while minimizing re-identification risks.

Synthetic data offers a promising path forward. By generating artificial genotypes that mimic the statistical properties of real cohorts, researchers can facilitate data sharing without exposing individual genomes [27]. Existing approaches range from simple frequency-based sampling to advanced deep generative models, such as Generative Adversarial Networks [13]. However, achieving both biological fidelity and adversarial robustness remains challenging, particularly given the high dimensionality and sparsity of genomic data [23].

To address these limitations, we propose an adaptive framework that governs the generative process through a feedback-driven optimization loop. Our main contributions are:

- We introduce a feedback-driven adaptive model-tuning mechanism with a state-persistent rollback strategy. The meta-algorithm refines synthetic outputs by jointly evaluating utility and privacy at each step.
- We design a Wasserstein generative adversarial network with gradient penalty (WGAN-GP) adapted to genomic data. The model handles discrete genotypes and high-dimensional sparsity through stability-oriented architectural choices that preserve complex genomic structure.
- We use a Membership Inference Attack protocol using a universal shadow pool that leverages likelihood-ratio signals to estimate membership risk. This feature enables efficient weakest-link privacy analysis by identifying the most vulnerable individuals.
- We benchmark our approach against state-of-the-art generative baselines and show that the returned model is stable, consistently producing high-utility and privacy-preserving synthetic datasets.

Our results show that the proposed framework captures complex genomic correlation structures while maintaining a quantified trade-off between privacy and utility. Our framework provides a scalable, model- and dataset-agnostic solution for genomic data management and secure data dissemination.

---

## 2 Background

**Genomic Variation and Representation.** Genomic datasets primarily track positions where the DNA sequence differs among individuals. In organisms like humans and mice, genetic information is inherited in pairs—one set from each parent. Consequently, each genetic coordinate (locus) is represented by two values, or alleles, which together form a genotype [19]. For computational purposes, this information is typically encoded into a discrete two-dimensional matrix [24]. In this structure, rows represent specific genetic variants and columns represent individual samples [21].

**The Variant Call Format (VCF).** VCF is the de facto standard for managing large-scale genomic data [10]. VCF files achieve data efficiency through a reference-based encoding scheme: rather than storing the complete sequence, the format only records positions that differ from a standard reference assembly [21]. As illustrated in Figure 1, a VCF file is structured into three segments:

- **Meta-information:** System-level headers defining file versions and technical specifications for data fields.
- **Fixed Fields:** Feature metadata, including chromosome (`CHROM`), physical position (`POS`), and the reference (`REF`) vs. alternative (`ALT`) states.
- **Samples Block:** The data matrix where genotypes are encoded numerically relative to the reference (`0` for reference, `1` or higher for mutations).

> *Figure 1: Structure of a Variant Call Format (VCF) file.* The figure illustrates a VCF file partitioned into Meta-Information lines (prefixed with `##`), a Header line (prefixed with `#`), Fixed Fields, and the Samples Block containing the genotype matrix for individual samples.

### The VCF Specification

VCF is a text file format (most likely stored in a compressed manner). It contains meta-information lines (prefixed with `##`), a header line (prefixed with `#`), and data lines each containing information about a position in the genome and genotype information on samples for each position (text fields separated by tabs). Zero length fields are not allowed, a dot (`.`) must be used instead. In order to ensure interoperability across platforms, VCF compliant implementations must support both LF (`\n`) and CR+LF (`\r\n`) newline conventions.

**Example VCF file:**

```
##fileformat=VCFv4.5
##fileDate=20090805
##source=myImputationProgramV3.1
##reference=file:///seq/references/1000GenomesPilot-NCBI36.fasta
##contig=<ID=20,length=62435964,assembly=B36,md5=f126cdf8a6e0c7f379d618ff66beb2da,species="Homo sapiens",taxonomy=x>
##phasing=partial
##INFO=<ID=NS,Number=1,Type=Integer,Description="Number of Samples With Data">
##INFO=<ID=DP,Number=1,Type=Integer,Description="Total Depth">
##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency">
##INFO=<ID=AA,Number=1,Type=String,Description="Ancestral Allele">
##INFO=<ID=DB,Number=0,Type=Flag,Description="dbSNP membership, build 129">
##INFO=<ID=H2,Number=0,Type=Flag,Description="HapMap2 membership">
##FILTER=<ID=q10,Description="Quality below 10">
##FILTER=<ID=s50,Description="Less than 50% of samples have data">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read Depth">
##FORMAT=<ID=HQ,Number=2,Type=Integer,Description="Haplotype Quality">
#CHROM POS     ID        REF ALT QUAL FILTER INFO                            FORMAT      NA00001        NA00002        NA00003
20     14370   rs6054257 G   A   29   PASS   NS=3;DP=14;AF=0.5;DB;H2          GT:GQ:DP:HQ 0|0:48:1:51,51 1|0:48:8:51,51 1/1:43:5:.,.
20     17330   .         T   A   3    q10    NS=3;DP=11;AF=0.017             GT:GQ:DP:HQ 0|0:49:3:58,50 0|1:3:5:65,3   0/0:41:3
20     1110696 rs6040355 A   G,T 67   PASS   NS=2;DP=10;AF=0.333,0.667;AA=T;DB GT:GQ:DP:HQ 1|2:21:6:23,27 2|1:2:0:18,2  2/2:35:4
20     1230237 .         T   .   47   PASS   NS=3;DP=13;AA=T                 GT:GQ:DP:HQ 0|0:54:7:56,60 0|0:48:4:51,51 0/0:61:2
20     1234567 microsat1 GTC G,GTCT 50 PASS   NS=3;DP=9;AA=G                  GT:GQ:DP    0/1:35:4       0/2:17:2       1/1:40:3
```

This example shows (in order): a good simple SNP, a possible SNP that has been filtered out because its quality is below 10, a site at which two alternate alleles are called, with one of them (T) being ancestral (possibly a reference sequencing error), a site that is called monomorphic reference (i.e. with no alternate alleles), and a microsatellite with two alternative alleles, one a deletion of 2 bases (TC), and the other an insertion of one base (T). Genotype data are given for three samples, two of which are phased and the third unphased, with per sample genotype quality, depth and haplotype qualities (the latter only for the phased samples) given as well as the genotypes. The microsatellite calls are unphased.

**Character encoding.** The character encoding of VCF files is UTF-8, a multi-byte encoding that is a strict superset of 7-bit ASCII. VCF files must not contain a byte order mark. Non-printable characters U+0000–U+0008, U+000B–U+000C, and U+000E–U+001F are disallowed. Line separators must be CR+LF or LF and are allowed only as line separators at the end of a line. Characters with special meaning (such as field delimiters `;` in INFO or `:` in FORMAT fields) must, for any other meaning, be represented with capitalized percent encoding:

| Encoding | Character |
|----------|-----------|
| `%3A` | `:` (colon) |
| `%3B` | `;` (semicolon) |
| `%3D` | `=` (equal sign) |
| `%25` | `%` (percent sign) |
| `%2C` | `,` (comma) |
| `%0D` | CR |
| `%0A` | LF |
| `%09` | TAB |

**Data types.** Data types supported by VCF are: Integer (32-bit, signed) and Float (32-bit IEEE-754, formatted to match one of the regular expressions `^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$` or `^[-+]?(INF|INFINITY|NAN)$`, case insensitive).

**Structural Dependencies.** The genomic data contained within the Samples Block is not a collection of independent variables. Due to the biological process of inheritance over many generations, certain variants on a chromosome tend to be transmitted together as blocks, a phenomenon known as Linkage Disequilibrium (LD) [22]. These correlations manifest as complex multivariate dependencies, meaning that the presence of a specific allele at one position is a strong statistical predictor of alleles at correlated positions. In other words, the observed allele at one locus serves as a significant statistical predictor of alleles at other loci in high LD. For any data synthesis effort, preserving these LD patterns is the primary benchmark of quality; failing to capture these non-random associations results in "hallucinated" genetic profiles that violate the structural integrity of real human populations [27].

**Biological Utility: MAF and Structural Dependencies.** The scientific validity of synthetic genomic data depends upon the faithful preservation of the statistical properties of the source population, in particular LD and Minor Allele Frequency (MAF). MAF characterizes the marginal distribution of the less common allele at a specific genomic coordinate [15]. Maintaining this distribution is essential for the synthetic dataset to reflect the allelic diversity of the original cohort [2]. Furthermore, as discussed above, genomic sequences are not independent variables but exhibit intricate LD correlations. Consequently, the accurate replication of these patterns serves as the primary benchmark for structural integrity. A failure to capture these utility markers leads to the generation of biologically inconsistent profiles that deviate from the structural constraints of real populations [27].

**Privacy Threat Model.** Genomic sequences are inherently vulnerable to Membership Inference Attacks (MIA) [23, 3] due to their high-dimensional and identifying properties. In this threat model, we assume an adversary attempts to determine if a specific record ($x$) was part of the original training cohort ($D_{org}$) by analyzing the synthetic output ($D_{syn}$). In our analysis, we adopt a conservative approach to identifying information leaks, prioritizing worst-case analysis. This design choice contrasts with potential alternatives such as average-case privacy. By quantifying the maximum re-identification risk among the most vulnerable individuals in a cohort, we establish a robust privacy lower bound for our generative framework.

---

## 3 Related Work

The generation of synthetic genomic data has transitioned from simple probabilistic sampling to complex deep learning architectures. Existing literature generally follows three methodological trajectories, each presenting distinct trade-offs between biological utility and privacy resilience.

**Frequency-Based and Algorithmic Baselines.** The most direct approach to genotype synthesis relies on observed population statistics. Independent variant sampling, governed by MAF, serves as the foundational baseline for generating artificial cohorts. While computationally simple and effective at masking the specific sequences of correlated variants—known as haplotypes—these methods inherently destroy the LD required for downstream genome-wide association studies (GWAS) [27]. To address this, shuffling and permutation-based algorithms were introduced to preserve local sequence structure by reconfiguring existing haplotypes [23]. However, these algorithmic approaches are limited by their inability to generate novel genetic manifolds; they essentially re-sample the existing population, which can lead to residual re-identification risks if the permutation blocks are insufficiently randomized [14]. Consequently, the primary limitation of these baselines is their failure to capture global multivariate correlations and their vulnerability to identity disclosure through record matching.

**Deep Generative Paradigms.** The advent of Generative Adversarial Networks (GANs) shifted the focus toward learning the high-dimensional latent distribution of genotypes. Early successes in discrete data, such as medGAN [6], demonstrated that adversarial training could capture complex correlations in tabular health records. Yelmen et al. [27] further extended this to genomics, demonstrating that GANs and Restricted Boltzmann Machines (RBMs) could outperform traditional statistical models in capturing population structure. Despite these gains, standard GANs are prone to mode collapse and training instability in the sparse, high-dimensional space of single-nucleotide polymorphisms. To mitigate these issues, Wasserstein-based architectures [13] have been explored, offering a more stable loss metric that correlates with the biological realism of the output. Nevertheless, these architectures lack inherent interpretability and formal constraints, making it difficult to guarantee that the learned distributions do not passively memorize rare, identifiable genomic sequences.

**The Privacy-Utility Trade-off.** A critical challenge in current research is the tension between data fidelity and privacy. While differential privacy provides formal guarantees, its application to genomic GANs often requires injecting significant noise, which can degrade the multivariate correlations and population-level structures vital for genomic utility [23]. Recent studies have highlighted that high-fidelity synthetic data is particularly vulnerable to MIA [3]. The main weakness in current literature is that privacy and utility are treated as independent post-processing steps rather than integrated objectives, often resulting in models that either preserve biological structure at the cost of high privacy risk or ensure privacy by rendering the data unusable for downstream genomic research.

Unlike existing static models that evaluate privacy post-hoc, our work uses an adaptive tuning approach. By integrating an MIA-based worst-case privacy evaluator directly into the synthesis pipeline, we address a significant gap in the literature: the lack of a standardized, computationally efficient framework that balances analytical utility with measurable individual-level privacy.

---

## 4 Generative Framework for Synthetic Genomic Data

### 4.1 Adaptive Model Tuning with Feedback-Driven Rollback

Training generative models for genomic data is inherently challenging due to the high dimensionality and sparsity of variant matrices, as well as the competing objectives of privacy and utility. To address these challenges, we introduce a feedback-driven adaptive model-tuning mechanism equipped with a rollback strategy that preserves the best-performing model state (Algorithm 1).

The core intuition is to initialize the process with the real dataset $D$ and iteratively improve the best-so-far synthetic dataset $D_{bsf}$, ensuring that privacy and utility remain above user-defined thresholds as the synthetic data progressively improves. Unlike conventional generative architectures that map noise to a fixed latent distribution [12], our generative model $M$ is state-aware: at each iteration, it produces a new candidate dataset by applying its current parameters to the best-so-far dataset $D_{bsf}$. This conditioning mechanism enables incremental refinement of genomic structures while maintaining a stable optimum model state $M_{bsf}$, which stores the best configuration discovered across the $N$ iterations.

At each iteration, the candidate dataset $D$ is evaluated using the privacy and utility functions $P(\cdot)$ and $U(\cdot)$ against the thresholds $\delta_p$ and $\delta_u$. A candidate is accepted only if it satisfies both thresholds and strictly improves upon the current best-so-far dataset $D_{bsf}$—prioritizing utility, with privacy serving as a tie-breaker. When this occurs, both $D_{bsf}$ and the model checkpoint $M_{bsf}$ are updated. Conversely, if the candidate violates a threshold or degrades performance, the algorithm rolls back to the last accepted dataset $D_{bsf}$ and its corresponding model state $M_{bsf}$. This mechanism prevents divergence, enforces monotonic utility improvement, and ensures that the optimization trajectory remains grounded in a biologically valid and privacy-preserving state.

> **Algorithm 1: Adaptive Model Tuning via Feedback-Driven Generation**
>
> **Input:** dataset $D$, generative model $M$, privacy $P(\cdot)$, utility $U(\cdot)$, privacy threshold $\delta_p$, utility threshold $\delta_u$, number of iterations $N$
> **Output:** Synthetic dataset $D_{bsf}$, optimized generative model $M_{bsf}$
>
> ```
> 1   D_bsf ← D
> 2   M_bsf ← M
> 3   for i = 1 to N do
> 4       D ← M(D_bsf)
> 5       if P(D) < δ_p ∨ U(D) < δ_u then
> 6           M ← M_bsf
> 7       else if U(D) > U(D_bsf) ∨ (U(D) = U(D_bsf) ∧ P(D) > P(D_bsf)) then
> 8           D_bsf ← D
> 9           M_bsf ← M
> 10      M ← Update(M, D_bsf)
> 11  return (D_bsf, M_bsf)
> ```

**Update Mechanism.** Following each iteration, the framework applies an update step (line 10) that adjusts the generative model based on the current best-so-far dataset $D_{bsf}$. This operation ensures that the model remains synchronized with the most recently validated synthetic state and incorporates the feedback obtained from the privacy–utility evaluation. Only generators whose parameters evolve with the synthetic dataset participate in this update; fixed-parameter models are excluded. The update mechanism provides the link between feedback and model refinement, enabling the framework to steer the generation process toward higher-quality synthetic data progressively. The concrete update rules for each generator type are described in the subsequent subsections.

### 4.2 Generation Methods

We consider three types of generation methods $M$: frequency, shuffling, and neural networks. Each method produces synthetic genotypes through a distinct mechanism and interacts differently with the adaptive tuning framework.

**Frequency-based Generation.** This generator provides a simple statistical baseline by reproducing the empirical genotype distribution observed in the real dataset. For each variant, we compute the relative frequency of each genotype category (e.g., 0/0, 0/1, 1/1) across all individuals, and synthetic samples are generated independently by sampling from these empirical distributions. During adaptive tuning, the update step resets the generator to the original frequencies, maintaining a stable anchor for marginal distribution matching. This method preserves per-variant statistics and serves as a lightweight baseline for assessing how more expressive generators improve upon simple distributional matching.

**Shuffling and Recombination.** This family of methods generates synthetic individuals by rearranging existing genetic material. Our Shuffling generator operates at the variant level (column-wise): a shuffling ratio determines the proportion of individuals whose alleles are fully permuted across the cohort, while the remaining individuals are copied directly from the original dataset. This ratio provides a smooth continuum between fully randomized genotypes and exact replicas of real individuals. During adaptive tuning, the update step aligns the shuffling ratio with the value stored in the current best-so-far model $M_{bsf}$. In contrast, the shuffling itself always operates on the original dataset to avoid drift. We contrast this with the recombination-based Reshape method of Cavinato et al. [4], which uses a Poisson process to simulate chromosomal crossover. By stitching together segments from multiple source individuals, this method creates synthetic mosaics that maintain the biological integrity of contiguous genomic blocks.

**Neural Networks.** Neural models aim to learn patterns in the joint distribution of genomic variants to generate new samples that reflect the structure of the real data [12]. We evaluate two architectures as independent generators: Restricted Boltzmann Machines (RBMs) and a Wasserstein GAN with Gradient Penalty (WGAN-GP), which we adapt to the characteristics of genotype matrices.

RBMs offer a simple probabilistic framework for modeling co-occurrence patterns between variants. Their two-layer structure forces all variants to interact through a shared set of latent units, allowing the model to learn common genotype configurations without assuming any spatial ordering or local neighborhood structure. This aspect makes RBMs a useful baseline for assessing how much genomic structure can be recovered using a lightweight model focused on lower-order relationships, and they have been shown to capture population-level patterns in genomic data [27].

To capture complex dependencies, we adapt a WGAN-GP architecture to genotype matrices. We first map discrete genotypes into a numerical space to enable continuous gradient-based learning. We use fully connected layers rather than convolutional layers because CNNs are designed for data (e.g., images) in which local patterns repeat across positions [17, 18]. In contrast, genomic correlations (e.g., LD) are region-specific and do not recur uniformly across the genome [22, 8]. This design avoids imposing an artificial image-like locality on the data. Finally, we use the Wasserstein objective with Gradient Penalty to ensure stable training on the sparse, high-dimensional distributions characteristic of genotype matrices [1, 13], preventing the training collapse often observed in simpler GAN formulations.

### 4.3 Utility Metrics

To evaluate the utility of a synthetic dataset, we use three complementary measures that capture population diversity, marginal variant statistics, and multivariate genomic structure.

**Genomic Diversity Distance.** We measure how well the synthetic data preserves population diversity using the Kolmogorov–Smirnov (KS) statistic. For each pair of individuals, we compute the fraction of genomic positions where their genotypes differ, corresponding to the normalized Hamming distance between their genotype vectors. Let $F_{real}(x)$ and $F_{syn}(x)$ denote the cumulative distribution functions of these pairwise distances, where $x$ is any possible distance value. The KS distance is the maximum difference between these two distributions:

$$D_{KS} = \sup_{x} \left| F_{real}(x) - F_{syn}(x) \right|.$$

Values close to 0 indicate that the synthetic data reproduces the diversity and relatedness structure of the real population.

**Allele Frequency Preservation.** We evaluate how well the synthetic data preserves variant-level statistics by comparing the minor allele frequencies (MAF) of the real and synthetic datasets. The MAF of a variant is the proportion of chromosomes that carry its less common allele. For each variant $i$, we compute the MAF in the real and synthetic data, and take the absolute difference between them. Averaging these differences over all $m$ variants yields:

$$\text{MAD}_{\text{MAF}} = \frac{1}{m} \sum_{i=1}^{m} \left| \text{MAF}_i^{real} - \text{MAF}_i^{syn} \right|.$$

Lower values indicate that the synthetic data closely matches the allele frequency spectrum of the real dataset.

**Linkage Disequilibrium Preservation.** We assess how well the synthetic data preserves linkage disequilibrium (LD) by comparing the LD values computed by PLINK [5] for the real and synthetic datasets. PLINK reports an LD score for each pair of variants within a sliding genomic window (e.g., 1 Mb), and we merge the real and synthetic LD outputs on matching variant pairs. LD preservation is quantified using two complementary metrics. The Pearson Correlation Coefficient (PCC) measures how well the overall LD pattern aligns between the two datasets. At the same time, the Mean Squared Error (MSE) captures the average squared deviation between corresponding LD values. Using both metrics is important: PCC evaluates pattern similarity and MSE absolute accuracy.

Let each matched pair of variants be indexed by $k = 1, \dots, K$, and let $L_k^{real}$ and $L_k^{syn}$ denote their LD values in the real and synthetic datasets.

$$\text{Pattern similarity (PCC):} \quad \text{PCC}_{\text{LD}} = \left| \text{corr}\left( \{L_k^{real}\}, \{L_k^{syn}\} \right) \right|.$$

$$\text{Absolute accuracy (MSE):} \quad \text{MSE}_{\text{LD}} = \frac{1}{K} \sum_{k=1}^{K} \left( L_k^{real} - L_k^{syn} \right)^2.$$

A higher PCC indicates stronger alignment between the relative LD patterns, while a lower MSE reflects a more accurate reproduction of absolute LD values.

### 4.4 Privacy Metric

Generative models trained on genomic data may inadvertently memorize specific individuals, allowing an adversary to infer whether a given genome was used during training. To quantify this risk, we use a membership inference attack (MIA) framework, which evaluates how easily an attacker can distinguish training individuals from non-training individuals based solely on the model's outputs. MIAs are widely used to assess privacy leakage in machine learning systems and provide a principled way to measure the extent of unintended memorization [3].

**Classical MIA setting.** In a standard shadow-model MIA [20, 26], the attacker trains multiple "shadow models" that mimic the behavior of the target generative model. Each shadow model is trained on a dataset where the attacker knows which individuals are included (IN) and which are excluded (OUT). By observing how the shadow models behave on IN versus OUT individuals, the attacker learns a decision rule that predicts membership for new samples. However, high-precision MIAs often require training a separate set of shadow models for each target individual, making them computationally infeasible for large cohorts.

**Universal shadow pool.** To overcome this limitation, we use a universal shadow pool: a fixed pool of $K$ shadow models trained once on random subsets of the population. Because each shadow model sees a different subset, the pool collectively induces the empirical IN and OUT distributions for every individual in the cohort. This design eliminates the need to retrain models per target record and makes full-cohort privacy evaluation computationally tractable.

**Likelihood Ratio Attack (LiRA).** For each individual $t$, we apply the Likelihood Ratio Attack (LiRA) [3], which compares how likely the generative model's outputs appear under the IN versus OUT distributions. The resulting log-likelihood ratio indicates how strongly the model behaves as if it had seen $t$ during training. Because raw LiRA values are theoretically unbounded, we convert each score into a probability using a logistic transformation, which maps the log-likelihood ratio into the interval $[0, 1]$. This step yields a membership probability $p(t)$ that reflects the likelihood that the model will treat $t$ as part of the training set.

**Weakest-link Privacy Gain.** To maintain the convention that higher values correspond to stronger privacy, we invert the membership probability into an individual-level privacy score. For a dataset $D$ with individuals $t \in D$, we define the weakest-link Privacy Gain as:

$$PG(D) = \min_{t \in D} \left( 1 - p(t) \right).$$

This metric captures the privacy of the "weakest link"—the least-protected individual $t$ in the dataset $D$. Values close to 1 indicate strong privacy, while values near 0 reveal that at least one individual remains vulnerable to membership inference. By focusing on the minimum gain, we ensure our adaptive framework protects the most exposed outliers in the cohort.

---

## 5 Experimental Evaluation

### 5.1 Environment

Experiments were performed on a high-performance computing cluster node running Ubuntu 24.04.4 LTS. To support training adversarial models and processing high-dimensional genomic matrices, we used a dedicated NVIDIA A100-SXM4-80GB GPU. The compute infrastructure featured an AMD EPYC 7543P 32-Core Processor and 200 GiB of allocated system memory, backed by a 1 PB Ceph storage system for scalable data management. The software stack was built on CUDA 12.4 and cuDNN 8.9.7. The generative framework and evaluation pipelines were implemented in Python 3.10, leveraging PyTorch for neural network operations and Scikit-learn for privacy risk assessment.

### 5.2 Datasets

We evaluate our framework on three publicly available genomic datasets that differ in organism, scale, missingness, and genotype complexity, providing a broad benchmarking environment for assessing generative performance under different conditions. Genotype complexity refers to the number and diversity of genotype encodings observed at each variant. Higher complexity increases the difficulty of modeling discrete genomic data.

The **Mouse Genomes Project (MGP)** dataset [16] contains near-complete genotype calls for inbred laboratory strains, resulting in no missing values and very low genotype complexity, with only a small set of distinct genotype classes appearing across variants. This controlled setting enables a clean baseline evaluation of structural fidelity.

The **HapMap Phase 3** dataset [9] offers high-quality, fully imputed human genotypes and moderate genotype complexity, consisting mostly of a limited number of common genotype classes per variant. This aspect makes it well-suited for benchmarking under stable, QC-filtered conditions.

Finally, the **1000 Genomes Project (Phase 3)** dataset [8] provides real-world whole-genome variation with substantial population diversity and high genotype complexity due to multiallelic variants [19], rare genotypes, and missing values. In our experiments, we use chromosome 22 (1kG Chr22), which retains the dataset's characteristics while reducing computational cost. This dataset captures the full complexity of human genomic structure and therefore represents the most challenging setting for evaluating privacy–utility trade-offs. Together, these datasets span controlled reference-quality genotypes, imputed population data, and heterogeneous real-world variation, enabling a thorough assessment of our generative framework.

**Table 1: Summary of genomic datasets used in the experimental evaluation.**

| Dataset | Samples | Variants | Missing Values | Genotype Complexity |
|---------|--------:|---------:|----------------|---------------------|
| MGP | 80 | 42,812 | No | Low, 3 classes |
| HapMap3 | 1,184 | 1,387,466 | Fully imputed | Moderate, 5 classes |
| 1kG Chr22 | 2,504 | 1,103,547 | Yes | High, 23 classes |

### 5.3 Results and Discussion

> *Figure 2: Rollback trajectories of WGAN-GP under MAD\_MAF and PCC\_LD.* Two subplots track metric values across run numbers (0–30): (a) MAD\_MAF rollback against a MAD threshold of 15% and a privacy threshold of 80%; (b) PCC\_LD rollback against a PCC threshold of 35% and a privacy threshold of 80%.

**Optimization Path and Backtracking Dynamics.** We analyze the performance of our meta-algorithm on real genomic data by evaluating it across key utility metrics—MAD\_MAF and PCC\_LD—on the MGP dataset, visualizing the resulting rollback trajectories of our best-performing model, WGAN-GP, in Fig. 2. Across all subplots, the x-axis represents the training iteration, while the y-axis simultaneously reports the utility value for the selected metric and the corresponding privacy score computed at the same iteration. We also computed the KS distance, but its trajectory closely matches that of MAD\_MAF, so we omit it here and focus on the two metrics that provide distinct diagnostic signal: MAD\_MAF (lower is better) and PCC\_LD (higher is better).

The MAD\_MAF trajectory in Fig. 2a shows a mostly smooth progression, with a mid-stage rollback at iterations 11–12 triggered by a drop in privacy below the threshold, followed by another rollback at iterations 13–14 where the MAD\_MAF value exceeded the last acceptable state; these events illustrate how the system corrects brief deviations while maintaining overall stability in MAF fidelity. In contrast, the PCC\_LD trajectory in Fig. 2b exposes degradations in long-range genomic structure that are not visible in MAD\_MAF, marked by late-stage rollback events beginning at iteration 16, where structural correlation collapsed and the system reverted to earlier, more stable states. This pattern reflects the greater difficulty of maintaining LD patterns during training. Notably, we find that the complementary MSE\_LD metric remains consistently low across all runs, confirming it does not provide additional diagnostic information beyond PCC\_LD. Taken together, the two subplots show that stabilizing MAD\_MAF is relatively straightforward, whereas PCC\_LD requires more careful intervention; the meta-algorithm adapts accordingly by selectively reverting to earlier states when LD fidelity deteriorates, ultimately converging to a stable, high-quality solution.

> *Figure 3: Privacy–utility trade-offs across different datasets.* Scatter plots of Min Privacy Gain versus Utility (PCC\_LD) for MGP, HapMap3, and 1KG Chr22, comparing RBM, Reshape, Frequency, Shuffling, and WGAN-GP.

**Privacy–Utility Comparison.** We evaluate how the meta-algorithm optimizes the generator models we propose and how the resulting best-performing checkpoints compare against state-of-the-art baselines (Figure 3). For each dataset, the meta-algorithm explores the generator's parameter space and returns the strongest performing variants, while RBM and Reshape serve as external baselines. Frequency and Shuffling consistently yield very low utility (PCC\_LD = 0.02–0.10), but their privacy levels vary widely across datasets, ranging from 0.40 to 0.98, indicating that simple perturbation-based generators do not reliably achieve strong privacy despite sacrificing structure. RBM and Reshape show the opposite pattern, achieving moderate to high LD preservation (0.20–0.88) but with limited privacy (0.10–0.82). In contrast, the WGAN-GP version of our generator, when optimized by the meta-algorithm, consistently identifies operating points that balance both objectives: it achieves high utility (0.57 on MGP, 0.86 on HapMap3, 0.71 on 1KG Chr22) together with strong privacy protection (0.72–0.94). These results demonstrate that the adaptive feedback loop effectively steers our generator toward states that preserve population-level structure without substantially compromising individual-level privacy.

> *Figure 4: Comparative analysis of MAF preservation.* The diagonal line ($y = x$) represents perfect frequency fidelity. Reported MAD values: Real (MAD = 0.000), Frequency (MAD = 0.004), Shuffling (MAD = 0.000), WGAN-GP (MAD = 0.008), RBM (MAD = 0.036), Reshape (MAD = 0.026).

**MAF Distributional Fidelity.** We evaluate distributional fidelity by comparing the MAF of generated variants against the ground truth (Figure 4). Simple baselines such as Shuffling and Frequency generation achieve near-perfect linearity but lack the structural complexity required for meaningful genomic utility. Among the more expressive models, the WGAN-GP under our meta-algorithm exhibits the highest precision (MAD: 0.0078), closely following the identity line across the full allele-frequency spectrum. In contrast, the RBM shows substantial dispersion (MAD: 0.0361), and the Reshape method displays a characteristic stair-step pattern indicative of discretization artifacts. These results confirm that our adaptive WGAN-GP approach preserves both first-order (MAF) and second-order (LD) statistical properties of the source population.

> *Figure 5: WGAN-GP Model 16 — Consistency Across Synthetic Datasets.* PCC\_LD and Privacy metric values across five independently generated synthetic datasets (Syn1–Syn5).

**Generative Consistency.** To assess whether the best-performing model returned by the meta-algorithm produces stable outputs rather than a single favorable sample, we conducted an additional robustness experiment on the MGP dataset. After identifying the optimal checkpoint (Model 16), we used it to generate five independent synthetic datasets and evaluated each using PCC\_LD and privacy gain (Figure 5). The results show tightly clustered PCC\_LD values between 0.60 and 0.63, indicating consistent reconstruction of pairwise genomic structure across generations. Privacy scores likewise remain stable, ranging from 0.89 to 0.91, indicating that the model remains robust to membership inference attacks. Together, these findings confirm that the selected model exhibits reliable generative behavior, producing reproducible synthetic datasets that preserve structural fidelity while sustaining robust privacy guarantees.

---

## 6 Conclusion

We presented a framework for iterative refinement of synthetic genomic data under explicit privacy constraints. A key strength of this framework is its plug-and-play design: it is agnostic to both the underlying generative architecture and the choice of privacy or utility metrics. Any metric can be incorporated as a monitoring signal, and the rollback mechanism adapts accordingly. Likewise, the method can wrap any generative architecture. The adaptive tuning algorithm guides the parameter updates through a feedback-driven iterative loop. We demonstrated this flexibility using a WGAN-GP architecture tailored to high-dimensional genotype matrices. Experimental evaluation demonstrates that the feedback-driven mechanism improves stability, particularly when preserving LD structure is challenging, and recovers higher-fidelity states through targeted rollbacks. To assess privacy, we compute membership-inference risk for all individuals simultaneously using a universal shadow pool, which provides the MIA scores needed to detect information leakage during the refinement process.

Future work will extend this framework in several directions. One avenue is to explore richer dimensions of utility, including downstream GWAS reproducibility metrics. Another direction of research involves evaluating the meta-algorithm across a broader class of architectures, such as diffusion models and autoregressive transformers. On the control level, future extensions can strengthen the refinement process itself. Adaptive rollback windows would allow the algorithm to scale the rollback distance based on the severity of a metric violation, rather than reverting to a fixed previous checkpoint. Finally, Pareto-frontier rollback controllers could replace single-threshold acceptance rules with multi-objective optimization.

---

## References

1. Arjovsky, M., Chintala, S., Bottou, L.: Wasserstein generative adversarial networks. In: Proceedings of the 34th International Conference on Machine Learning - Volume 70. p. 214–223. ICML'17, JMLR.org (2017)
2. Auton, A., Brooks, L.D., Durbin, R.M., et al.: A global reference for human genetic variation. Nature 526(7571), 68–74 (2015)
3. Carlini, N., Chien, S., Nasr, M., Song, S., Terzis, A., Tramer, F.: Membership inference attacks from first principles. In: 2022 IEEE Symposium on Security and Privacy (SP). pp. 1897–1914. IEEE (2022)
4. Cavinato, T., Rubinacci, S., Malaspinas, A.S., Delaneau, O.: A resampling-based approach to share reference panels. Nature Computational Science 4(5), 360–366 (2024)
5. Chang, C.C., Chow, C.C., Tellier, L.C., Vattikuti, S., Purcell, S.M., Lee, J.J.: Second-generation plink: rising to the challenge of larger and richer datasets. Gigascience 4(1), s13742–015 (2015)
6. Choi, E., Biswal, S., Glassman, B., Duke, J., Stewart, W.F., Sun, J.: Generating multi-label discrete patient records using generative adversarial networks. In: Proceedings of the 2nd MLHC. pp. 286–305. PMLR (2017)
7. Conboy, C.: Consent and privacy in the era of precision medicine and biobanking genomic data. American Journal of Law & Medicine 46(2–3), 167–187 (2020)
8. Consortium, T.1.G.P.: A global reference for human genetic variation. Nature 526(7571), 68–74 (2015)
9. Consortium, T.I.H.: Integrating common and rare genetic variation in diverse human populations. Nature 467(7311), 52–58 (2010)
10. Danecek, P., Auton, A., Abecasis, G., Albers, C.A., Banks, E., DePristo, M.A., Handsaker, R.E., Lunter, G., Marth, G.T., Sherry, S.T., et al.: The variant call format and vcftools. Bioinformatics 27(15), 2156–2158 (2011)
11. European Parliament and Council of the European Union: General data protection regulation (gdpr). https://eur-lex.europa.eu/eli/reg/2016/679/oj (2016), regulation (EU) 2016/679, Accessed: 2026-04-10
12. Goodfellow, I., Bengio, Y., Courville, A.: Deep Learning. MIT Press (2016), http://www.deeplearningbook.org
13. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., Courville, A.C.: Improved training of wasserstein gans. In: Advances in Neural Information Processing Systems (NeurIPS). vol. 30 (2017)
14. Gymrek, M., McGuire, A.L., Golan, D., Halperin, E., Erlich, Y.: Identifying personal genomes by surname inference. Science 339(6117), 321–324 (2013)
15. Hartl, D.L., Clark, A.G.: Principles of population genetics. Sinauer Associates, Sunderland, MA (2007)
16. Keane, T.M., Goodstadt, L., Danecek, P., et al.: Mouse genomic variation and its effect on phenotypes. Nature 477(7364), 289–294 (2011)
17. LeCun, Y., Bengio, Y., Hinton, G.: Deep learning. Nature 521(7553), 436–444 (2015)
18. Libbrecht, M.W., Noble, W.S.: Machine learning applications in genetics and genomics. Nature Reviews Genetics 16(6), 321–332 (2015)
19. Pierce, B.A.: Genetics: A conceptual approach. Macmillan Higher Education, New York, NY (2017)
20. Salem, A., Zhang, Y., Humbert, M., Berrang, P., Fritz, M., Backes, M.: Ml-leaks: Model and data independent membership inference attacks and defenses on machine learning models. In: Network and Distributed System Security Symposium (NDSS) (2019)
21. samtools: The variant call format specification vcfv4.4 and bcfv2.2. https://github.com/samtools/hts-specs (2024), Accessed: 2026-04-10
22. Slatkin, M.: Linkage disequilibrium—understanding the evolutionary past and informing the genetic future. Nature Reviews Genetics 9(6), 477–485 (2008)
23. Stadler, T., Oneto, L., Troncoso, C.: Synthetic data–anonymisation groundhog day. In: 31st USENIX Security Symposium (USENIX Security 22). pp. 1451–1468 (2022)
24. Tanjo, T., Kawai, Y., Tokunaga, K., Ogasawara, O., Nagasaki, M.: Practical guide for managing large-scale human genome data in research. Journal of Human Genetics 66(1), 39–52 (2021)
25. US Department of Health and Human Services: Health insurance portability and accountability act of 1996 (hipaa). https://www.hhs.gov/hipaa/index.html (1996), public Law 104-191, Accessed: 2026-04-10
26. Ye, J., Maddi, A., Murakonda, S.K., Bindschaedler, V., Shokri, R.: Enhanced membership inference attacks against machine learning models. In: Proceedings of the 2022 ACM SIGSAC Conference on Computer and Communications Security. pp. 3093–3106 (2022)
27. Yelmen, B., Decelle, A., Ongaro, L., Marnetto, D., Tallec, C., Montinaro, F., Furtlehner, C., Pagani, L., Jay, F.: Creating artificial human genomes using generative neural networks. PLoS Genetics 17(2), e1009303 (2021)
