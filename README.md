# SUM2HLA

## (1) Introduction

**SUM2HLA** performs __Human Leukocyte Antigen (HLA) fine-mapping__ using only GWAS summary statistics of a target disease, eliminating the need for individual-level genotype data.

SUM2HLA enhances analytical resolution by calculating the **Approximated Posterior Probability (APP)** of causality for each candidate marker—a 2-field classical HLA allele or an amino acid position—by leveraging joint-association information, which offers higher resolution than marginal p-values.

Using the GWAS summary statistics of the target disease and a reference correlation matrix, SUM2HLA identifies putative causal HLA loci with the highest APP and performs **Stepwise Conditional Analysis (SWCA)** to detect independent HLA loci.



## (2) Requirements and Installation

### (2-1) Operating System (OS)

SUM2HLA supports Linux and macOS. Windows is supported only via the Windows Subsystem for Linux (WSL).

We have specifically tested SUM2HLA on the following environments:
- Linux: CentOS 7
- macOS: Sequoia (v15.7.2; Intel) and Tahoe (v26.1; M1 Pro)
- Windows: Windows 11 WSL-Ubuntu 22.04.5 LTS and 24.04.3 LTS


### (2-2) Prerequisites: Anaconda or Miniconda

We assume that the latest version of **Anaconda** (or **Miniconda**) is installed on your system to utilize `conda`.


> Tip: We recommend **Miniconda**, the lightweight alternative to Anaconda, as it allows you to use `conda` while keeping the initial installation of unnecessary Python packages to a minimum. (https://www.anaconda.com/docs/getting-started/miniconda/install)



### (2-3) Clone the Repository

Ensure that `git` is installed on your system. Clone this repository and move to the directory using the following commands:

```bash
git clone https://github.com/WansonChoi/SUM2HLA.git
cd SUM2HLA/
```


### (2-4) Create a Conda Environment

Create an environment named "SUM2HLA" using the repository's `CONDA.SUM2HLA.yml` file:

```bash
conda env create -f CONDA.SUM2HLA.yml
```

This command installs everything required by SUM2HLA, including PLINK and `git-lfs`. The same environment file resolves to the same package versions on `linux-64`, `osx-64`, and `osx-arm64`.

> Note: SUM2HLA runs on CPUs and does not require a GPU. A GPU offers no practical benefit at this scale: the example below finishes in well under one minute on a laptop CPU.

> Note: You only need to create the environment once. For future usage, you can skip this step and proceed directly to activation.


### (2-5) Activate and Fetch Example Data

After creating the environment, activate it and download the two large reference matrices (approximately 820 MB in total). This step is crucial for running the example successfully.


First, activate the SUM2HLA environment:

```bash
conda activate SUM2HLA
```

Next, use the git-lfs tool installed within the environment to initialize and fetch the actual data files:

```bash
git lfs install --local
git lfs pull
```

Why are these commands necessary?

- `git lfs install --local`: We use the --local option to ensure the configuration is applied only to this repository using the version installed in our Conda environment, without modifying or conflicting with your global system settings.

- `git lfs pull`: Even after a successful `git clone`, the two large matrices for the example reference panel may be present only as small pointer files. `git lfs pull` downloads the actual files:
	- `example/REF_1kG.EUR.hg19.SNP+HLA.NoNA.PSD.ld.gz` (382 MB): the correlation matrix for fine-mapping.
	- `example/REF_1kG.EUR.hg19.SNP+HLA.EM_haplotype_r2.npy` (434 MB): the EM/haplotype r² matrix for clumping.



> Note: These two git-lfs commands also need to be performed only once during the initial setup.



## (3) Running an Example

With the SUM2HLA environment activated, run SUM2HLA using the provided example data:

```bash
python SUM2HLA.py \
	--sumstats example/WTCCC.RA.GWASsummary.N4798.assoc.logistic \
	--ref example/REF_1kG.EUR.hg19.SNP+HLA \
	--out OUT.WTCCC_RA.REF_1kG.EUR
```

This example uses GWAS summary statistics for Rheumatoid arthritis (RA) and a **1000 Genomes (1kG) Project European** reference dataset, both provided in this repository.

### Note on the reference panel provided in this repository

The reference panel in `example/` is provided **for the example run only**.

All analyses in our paper were performed with the Type 1 Diabetes Genetics Consortium (T1DGC) reference panel. That panel is available only upon request for research purposes, so we cannot redistribute it here. Instead, we provide a reference panel that we built from the publicly available 1000 Genomes Project EUR reference panel distributed with CookHLA, using the same steps we applied to the T1DGC reference panel.

We verified this panel only to the extent of confirming that the example run works correctly. We did not benchmark it as extensively as the T1DGC reference panel, and we therefore recommend against using it for actual analyses. To build a reference panel for your own analyses, follow the procedure in the Wiki: [Constructing the T1DGC Reference Correlation Matrix](https://github.com/WansonChoi/SUM2HLA/wiki/Constructing-the-T1DGC-Reference-Correlation-Matrix).

Expected Runtime: Less than one minute on a CPU (approximately 35 seconds on an Apple M5 laptop; no GPU used).

Once finished, you can deactivate the environment:

```bash
conda deactivate
```



## (4) Output Files

For each run, SUM2HLA generates **one `*.APP` file per candidate set**, the summary-imputed z-scores, and the result of the Stepwise Conditional Analysis (SWCA).

### (4-1) The `*.APP` Files

SUM2HLA reports the approximated posterior probability (APP) of causality **separately for three candidate sets**, so that you can choose the set you want to analyze:

| File | Candidate set |
| :--- | :--- |
| `*.AA+HLA.APP` | 2-field classical HLA alleles **and** amino acid positions (the set used in our paper) |
| `*.HLA.APP` | 2-field classical HLA alleles only |
| `*.AA.APP` | amino acid positions only |

Each file is self-contained: the `APP` values are normalized **within that candidate set**, so they sum to 1.0 over the markers of that set. The `rank`, `rank_p`, and `CredibleSet(99%)` columns are likewise computed within the set. A marker therefore receives a different APP in `*.AA+HLA.APP` than in `*.AA.APP`, because the two sets have different denominators.

> Note: One-field (allele group) markers such as `HLA_A_01` are not used in any candidate set; only 2-field classical HLA alleles such as `HLA_A_0101` are. Amino acid markers are restricted to positions of the mature HLA protein, so signal-peptide positions (negative position numbers) are excluded.

Each file contains one row per marker in the corresponding candidate set and 11 columns, sorted in descending order by `APP`. The example below is from `*.AA+HLA.APP`.

| rank | rank_p | SNP | A1 | A2 | APP | CredibleSet(99%) | LL+Lprior | LL+Lprior_diff | LL+Lprior_diff_acc | logAPP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 0.0 | HLA_DRB1_0401 | P | A | 0.9990284113199699 | True | 267.49583887811696 | 0.0 | 0.0 | -0.0009720609782561951 |
| 2 | 0.0006729... | AA_DRB1_120_32657518_S | P | A | 0.0009124095052374865 | False | 260.4973892893272 | 6.998449588789754 | 6.998449588789754 | -6.99942164976801 |
| 3 | 0.0013458... | AA_DRB1_120_32657518_N | P | A | 2.2863358732403616e-05 | False | 256.8108359548819 | 3.686553334445307 | 10.68500292323506 | -10.685974984213317 |
| 4 | 0.0020188... | AA_DRB1_11_32660115_V | P | A | 2.286335873239322e-05 | False | 256.81083595488144 | 4.547473508864641e-13 | 10.685002923235515 | -10.685974984213772 |
| 5 | 0.0026917... | AA_DRB1_33_32660049 | H | N | 2.6559443656686742e-06 | False | 254.65810066586485 | 2.15273528901659 | 12.837738212252106 | -12.838710273230362 |

Column Descriptions:
1. SNP: The marker label of the classical HLA allele or amino acid position.
2. A1: The effect allele, as defined in the reference panel (`.bim` file, 5th column).
3. A2: The non-effect allele, as defined in the reference panel (`.bim` file, 6th column).
4. APP: The causal posterior probability.
5. CredibleSet(99%): Indicates whether the variant is included in the 99% credible set (accumulated top APPs reaching 0.99).
6. rank: The rank of the variant (The variant with the highest APP has a rank of 1).
7. rank_p: The percentile rank among all $h$ markers of the candidate set.
	- Note: The highest APP variant has a rank_p of 0.0 (calculated as $0 / h$). The 2nd highest is $1 / h$.
8. LL+Lprior: The sum of the log-likelihood (calculated using observed association z-scores and the reference correlation matrix via multivariate normal distribution) and the log-prior probability. This value is used to calculate logAPP.
9. logAPP: The natural logarithm of the posterior probability, derived from the LL+Lprior column before conversion to the final APP.
10. LL+Lprior_diff: The difference in LL+Lprior values between two adjacent variants in the sorted list.
11. LL+Lprior_diff_acc: The difference in LL+Lprior values between the top-ranked variant (rank 1) and the current variant (rank N).



### (4-2) The `*.r2pred0.6.ma.SWCA.dict` File

This file contains the results of the Stepwise Conditional Analysis (SWCA) in JSON format. The SWCA is performed on the `AA+HLA` candidate set.

```bash
{
    "ROUND_1": [
        "HLA_DRB1_0401"
    ],
    "ROUND_2": {
        "AA_DRB1_13_32660109_HF": {
            "AA_DRB1_96_32657590_HQ": {
                "r": -0.948524,
                "r2": 0.899698
            },
            "AA_DRB1_96_32657590_YE": {
                "r": 0.950814,
                "r2": 0.904046
            },
```

- ROUND_1: Represents the top candidate identified with the highest APP.
- ROUND_2 (and subsequent rounds): Represents the results of SWCA.
	- The key (e.g., "AA_DRB1_13_32660109_HF") represents the **independent HLA locus** identified in that round.
	- The dictionary nested under this key lists the variants that are **clumped** with this independent variant.
	- The innermost dictionary provides the correlation values ($r$ and $r^2$) between the clumped marker and the identified independent HLA locus.

> Note: In ROUND_2 of this example, `AA_DRB1_13_32660109_HF` and `AA_DRB1_11_32660115_SGP` are joint top candidates: they are perfectly correlated ($r = -1$) in the 1kG EUR reference panel and have the same conditional p-value. Which of the two is reported can differ between computing environments.

### (4-3) The `*.Z_imputed` File

Before the SWCA, SUM2HLA estimates the marginal association z-score of each binary marker from the z-scores of the clumped SNPs in your GWAS summary statistics (summary imputation). This file contains the results, with one row for each binary marker in the `AA+HLA` candidate set, in the order of the reference panel. The example below shows the rows for the top three markers in the `*.AA+HLA.APP` example above.

| SNP | Conditional_mean | Conditional_var | r2_pred | CHR | A1 | A2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HLA_DRB1_0401 | 24.532588262433304 | 0.09556551050492934 | 0.9044344894950707 | 6 | P | A |
| AA_DRB1_120_32657518_S | -24.934971435804567 | 0.025208305793772867 | 0.9747916942062271 | 6 | P | A |
| AA_DRB1_120_32657518_N | 24.848091426222183 | 0.017250779958621565 | 0.9827492200413784 | 6 | P | A |

Column Descriptions:
1. SNP: The marker label of the classical HLA allele or amino acid position.
2. Conditional_mean: The summary-imputed z-score, i.e., the conditional expectation of the marker's z-score given the z-scores of the clumped SNPs.
3. Conditional_var: The conditional variance of the imputed z-score (the corresponding diagonal entry of the conditional covariance matrix).
4. r2_pred: The imputation accuracy, calculated as 1 − Conditional_var. Only binary markers with r2_pred ≥ 0.6 enter the SWCA; `r2pred0.6` in the SWCA file name refers to this threshold.
5. CHR: The chromosome.
6. A1: The effect allele, as defined in the reference panel (`.bim` file, 5th column).
7. A2: The non-effect allele, as defined in the reference panel (`.bim` file, 6th column).

### (4-4) Other Output Files

For details on additional output files, please refer to the Wiki section.



## (5) How to create a reference dataset for SUM2HLA?

Detailed instructions are available in the Wiki section (https://github.com/WansonChoi/SUM2HLA/wiki/Constructing-the-T1DGC-Reference-Correlation-Matrix).

Provide a prefix to `--ref`, not a single file. SUM2HLA uses the prefix to locate four files. All four files are required, and both matrices must use double precision:

| File | Used for |
| :--- | :--- |
| `<prefix>.bim` | marker names, positions, and alleles in the reference panel |
| `<prefix>.FRQ.frq` | allele frequencies |
| `<prefix>.NoNA.PSD.ld` (or `.ld.gz`) | correlation matrix for fine-mapping |
| `<prefix>.EM_haplotype_r2.npy` | EM/haplotype r² matrix for clumping |

Genotype files (`.bed` and `.fam`) are needed only to build the two matrices. SUM2HLA does not read genotypes during execution. Once the matrices are available alongside the marker and frequency files, you can run SUM2HLA even where genotypes cannot be shared.



## (6) Summary Statistics from the Paper

We provide the output summary statistics corresponding to the main analyses presented in our manuscript. These files are located in the [`results/`](results/) directory.

### Directory Structure


| Directory | Dataset / Analysis | Description | Related Figures/Tables |
| :--- | :--- | :--- | :--- |
| **`MVP`** | Million Veteran Program | HLA fine-mapping results for 131 disease traits. | Figure 2, Table 2 |
| **`Consortium`** | Consortium-scale Summaries | HLA fine-mapping results for 10 autoimmune diseases. | Table 2 |
| **`WTCCC`** | Wellcome Trust Case Control Consortium | HLA fine-mapping results for RA and T1D, plus genotype-based gold-standard summary statistics for the same two diseases. | Figure 5 |
| **`UKB_FG`** | UK Biobank & FinnGen | HLA fine-mapping results for 33 disease traits, including 24 used for genotype-based validation. | Figures 3 and 4, Table 1 |
| **`8_1AH`** | UK Biobank & FinnGen, consortium-scale summaries | HLA fine-mapping results with a binary marker for the 8.1 ancestral haplotype (8.1 AH), for 33 disease traits from UK Biobank & FinnGen, plus Systemic lupus erythematosus, Sjögren's syndrome, and Celiac disease from consortium-scale summaries. | Figure 6, Supplementary Table 7 |

### File Naming Convention

For each trait in `MVP/`, `Consortium/`, `WTCCC/`, and `UKB_FG/`, we provide one file per candidate set and one file containing summary-imputed z-scores:

- `{Dataset}.{Trait}.AA+HLA.APP`
- `{Dataset}.{Trait}.HLA.APP`
- `{Dataset}.{Trait}.AA.APP`
- `{Dataset}.{Trait}.Z_imputed`

File names in `MVP/` and `Consortium/` include a study accession after the trait name (for example, `MVP.Vitiligo.GCST90476174.AA+HLA.APP`). In `WTCCC/`, we include `SUM2HLA` in result file names to distinguish the results from the genotype-based gold-standard files in the same directory (for example, `WTCCC.RA.N4798.GT.*`).

All three candidate sets are drawn from the 1,474 binary markers in the T1DGC reference panel. `AA+HLA` includes all 1,474 binary markers. `HLA` includes 298 binary markers for 2-field classical HLA alleles. `AA` includes 1,176 binary markers for amino acid positions. The genotype-based files in `WTCCC/` cover the same 1,474 markers. We retained rows even when the gold-standard pipeline could not produce statistics for a marker.

### `8_1AH/`

These files contain results from the 8.1 AH-aware version of SUM2HLA. For this analysis, we added one binary marker for the 8.1 AH, `HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201`, to the T1DGC reference panel. The marker indicates that _HLA-C\*07:01_, _HLA-B\*08:01_, _HLA-DRB1\*03:01_, and _HLA-DQB1\*02:01_ occur together on the same chromosome. We then ran SUM2HLA with `--include-HLAh` and `--skip-SWCA`. See the [Wiki](https://github.com/WansonChoi/SUM2HLA/wiki/Adding-a-Binary-Marker-for-a-Predefined-HLA-Haplotype) for instructions on adding the marker to a reference panel.

Each trait has one file: `{Dataset}.{Trait}.HLA+HLAh.APP`. The candidate set contains 299 binary markers: one 8.1 AH binary marker and 298 binary markers for 2-field classical HLA alleles. Trait names match those in `UKB_FG/` and `Consortium/`.


## (7) Citation

Under review.

## (8) License

The SUM2HLA source code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). It is free for noncommercial use, including academic research. For commercial use, please contact the corresponding author.
