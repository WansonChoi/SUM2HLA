This section describes the procedure for generating the Type 1 Diabetes Genetics Consortium (T1DGC) reference correlation matrix used in the SUM2HLA paper.

The process consists of three main steps:
1. **Acquiring the T1DGC reference dataset**
2. **Preprocessing**
3. **Correlation matrix calculation**


## 1. Acquiring the T1DGC Reference Dataset

The T1DGC reference panel dataset can be requested for academic research purposes via the following link: [https://repository.niddk.nih.gov/study/173](https://repository.niddk.nih.gov/study/173). As this dataset contains individual-level data and involves potential privacy issues, you must request and download the data directly through the provided link.

Upon downloading, the dataset consists of the following 6 files:

- `T1DGC_REF.bed`
- `T1DGC_REF.bim`
- `T1DGC_REF.fam`
- `T1DGC_REF.FRQ.frq`
- `T1DGC_REF.bgl.phased`
- `T1DGC_REF.markers`


_(Note: The output prefix "T1DGC_REF" may vary slightly depending on the downloaded version.)_

While these 6 files are originally intended for HLA imputation using **SNP2HLA**, **SUM2HLA** only requires the three PLINK genotype files (`T1DGC_REF.{bed,bim,fam}`) to construct the reference correlation matrix.

## 2. Preprocessing

We perform the following key preprocessing steps on the three T1DGC PLINK genotype files (original T1DGC genotype data, hereafter; M=8,961):

- **Liftover:** Convert genomic coordinates from hg18 to hg19.
- **Exclusion:** Remove strand-ambiguous SNPs (i.e., SNPs with A/T or G/C allele pairs).
- **Allele Harmonization:** Unify allele character sets with the bi-allelic SNPs from the 1000 Genomes Project (1kG) open genotype dataset (i.e., resolving strand flips).
- **Allele Matching:** Match the effect and non-effect alleles to those in the 1kG genotype data.

Since we assume all input GWAS summary statistics for SUM2HLA will be in **hg19**, we performed a liftover of all T1DGC genotype markers to hg19 (the distributed T1DGC dataset is in hg18 by default). Subsequently, we excluded all strand-ambiguous SNPs (A/T or G/C pairs) as their effect direction cannot be unambiguously determined.

To harmonize the allele characters and effect/non-effect alleles with the 1kG dataset, we downloaded the chromosome 6 genotype data (`ALL.chr6.shapeit2_integrated_v1a.GRCh38.20181129.phased.vcf.gz`) from the [1000 Genomes Project FTP site](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20181203_biallelic_SNV/). Since the 1kG data is in hg38, we also lifted it over to hg19.

We then performed an `inner_join` between the 1kG marker set and the T1DGC marker set based on hg19 positions to determine which SNPs required flipping (i.e., `plink --flip`) and which allele should be set as the effect or non-effect allele (`T1DGC_prepr/EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.txt`). Based on this, we prepared three auxiliary files for preprocessing:

1. `T1DGC_prepr/EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.ToFLIP`: Markers requiring a strand flip.
2. `T1DGC_prepr/EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.a2-allele`: Specifies the non-effect allele for each marker.
3. `T1DGC_prepr/EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.v2_rs17354619.ToExtract`: The subset of markers to extract.


We processed the T1DGC genotype by splitting it into SNP markers and HLA binary markers. First, we flipped the SNPs and matched the effect directions using the following command:

```bash
plink --make-bed \
    --bed T1DGC_REF.bed \
    --bim T1DGC_REF.hg19.bim \
    --fam T1DGC_REF.fam \
    --extract EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.v2_rs17354619.ToExtract \
    --flip EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.ToFLIP \
    --a2-allele EFF_DIREC_PANEL.T1DGC.vs.1kG_30x+dbSNP.a2-allele 2 1 \
    --allow-no-sex \
    --out SUM2HLA.T1DGC_REF.hg19
```

- `--bed`, `--bim`, `--fam`: Input the original T1DGC files.
- `--extract`, `--flip`, `--a2-allele`: Input the auxiliary files prepared for preprocessing.
- In this example, the output prefix is assumed to be `SUM2HLA.T1DGC_REF.hg19`.


Next, we subsetted the HLA binary markers:

```bash
plink --make-bed \
    --bed T1DGC_REF.bed \
    --bim T1DGC_REF.hg19.bim \
    --fam T1DGC_REF.fam \
    --extract REF_T1DGC.hg19.HLA.ToExtract \
    --a1-allele REF_T1DGC.hg19.HLA.a1_allele \
    --out SUM2HLA.T1DGC_REF.hg19.HLA \
    --allow-no-sex --keep-allele-order 
```

We prepared `REF_T1DGC.hg19.HLA.ToExtract` and `REF_T1DGC.hg19.HLA.a1_allele` in the `T1DGC_prepr/` directory of this repository for preprocessing the HLA binary markers. Similar to the SNP subsetting, these files are used to extract only the HLA binary markers. The output prefix here is assumed to be `SUM2HLA.T1DGC_REF.hg19.HLA`.

Finally, we merged the preprocessed SNP file (`SUM2HLA.T1DGC_REF.hg19.{bed,bim,fam}`) and the HLA binary marker file (`SUM2HLA.T1DGC_REF.hg19.HLA.{bed,bim,fam}`):

```bash
plink --make-bed \
    --bfile SUM2HLA.T1DGC_REF.hg19 \
    --bmerge SUM2HLA.T1DGC_REF.hg19.HLA \
    --out SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --allow-no-sex --keep-allele-order 
```


We also generated the allele frequency information for the merged dataset:

```bash
plink --freq \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --out SUM2HLA.T1DGC_REF.hg19.SNP+HLA.FRQ \
    --allow-no-sex --keep-allele-order 
```

_Note: Throughout these processes, samples were not filtered. We utilized the full N=5,225 samples as provided in the distribution._


## 3. Correlation Matrix Calculation

From the merged genotype (`SUM2HLA.T1DGC_REF.hg19.SNP+HLA.{bed,bim,fam}`) we precompute **two** matrices:

1. **`.NoNA.PSD.ld`** — the correlation matrix used for the Bayesian fine-mapping (§3-1).
2. **`.EM_haplotype_r2.npy`** — the EM/haplotype-r² matrix used for **summary-based clumping** (§3-2).

Both are derived from the genotype at this preprocessing stage, so that **running SUM2HLA itself does not require the genotype (`.bed`/`.fam`)** — it works purely from the GWAS summary statistics and these precomputed matrices (see Conclusion).

### 3-1. Fine-mapping correlation matrix (`.NoNA.PSD.ld`)

We first compute the raw correlation matrix with PLINK:

```bash
plink --r square \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --out SUM2HLA.CORR.T1DGC_REF.hg19.SNP+HLA \
    --allow-no-sex --keep-allele-order 
```

This generates a raw correlation matrix (`SUM2HLA.CORR.T1DGC_REF.hg19.SNP+HLA.ld`) with dimensions 8205 x 8205. However, this raw matrix contains **NA** values in some cells and is not **positive semi-definite (PSD)**.

To address this, we set NA values on the diagonal to `1.0` and off-diagonal NA values to `0.0`, then apply eigenvalue clipping to make the matrix PSD. We provide the `wrapper_make_SUM2HLA_LDmatrix()` function in `src/Util.py` to handle these corrections.

```Python
import src.Util as Util

fpath_corr_matrix_raw = "SUM2HLA.CORR.T1DGC_REF.hg19.SNP+HLA.ld"
fpath_bim_SNP_HLA     = "SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim"
out                   = "SUM2HLA.T1DGC_REF.hg19.SNP+HLA.NoNA.PSD.ld"

Util.wrapper_make_SUM2HLA_LDmatrix(fpath_corr_matrix_raw, fpath_bim_SNP_HLA, out)
```

The `wrapper_make_SUM2HLA_LDmatrix()` function requires the raw correlation matrix file, the bim file of the merged/preprocessed T1DGC genotype, and the desired output filename. Running it produces the fine-mapping correlation matrix `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.NoNA.PSD.ld` (NA-corrected and PSD).

### 3-2. EM/haplotype-r² matrix for summary-based clumping (`.EM_haplotype_r2.npy`)

SUM2HLA clumps the input GWAS summary statistics **without a genotype/PLINK dependency**. It reproduces PLINK 1.9 `--clump` from summary statistics plus a precomputed **EM (haplotype-frequency) r²** matrix — this is the exact statistic that `--clump` uses internally (the one reported by `plink --ld`), and it is **not** the genotypic `--r`/`--r2`. We therefore precompute this EM r² matrix once, using `wrapper_make_EM_haplotype_r2_matrix()` in `src/em_r2.py`:

```Python
from src.em_r2 import wrapper_make_EM_haplotype_r2_matrix

wrapper_make_EM_haplotype_r2_matrix(
    "SUM2HLA.T1DGC_REF.hg19.SNP+HLA",                      # bfile prefix (.bed/.bim/.fam)
    "SUM2HLA.T1DGC_REF.hg19.SNP+HLA.EM_haplotype_r2.npy")  # output
```

or equivalently from the command line:

```bash
python src/em_r2.py \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --out   SUM2HLA.T1DGC_REF.hg19.SNP+HLA.EM_haplotype_r2.npy
```

This writes an M×M matrix as a NumPy `.npy` file (row/col order identical to the `.bim` order, diagonal = 1). The computation is memory/compute-intensive (a few minutes and several GB of RAM for ~8,000 markers), but it only needs to be done **once per reference panel**.

This completes the creation of the two reference matrices, the core precomputed inputs for SUM2HLA.

## Conclusion

Because SUM2HLA runs from summary statistics and the two precomputed matrices, it does **not** need the reference genotype (`.bed`/`.fam`) at run time. The following **4 files** are the reference inputs actually used when running SUM2HLA:

- `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim`
- `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.FRQ.frq`
- `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.NoNA.PSD.ld` (fine-mapping correlation matrix; §3-1)
- `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.EM_haplotype_r2.npy` (clumping EM r²; §3-2)

The genotype files (`.bed`, `.fam`) are only required during the preprocessing above, to *build* the `.NoNA.PSD.ld` and `.EM_haplotype_r2.npy` matrices; they are not read when SUM2HLA runs.

You can simply plug the output prefix `SUM2HLA.T1DGC_REF.hg19.SNP+HLA` (or your specific prefix) into the `--ref` argument of SUM2HLA; the four files above are resolved from that prefix.

To facilitate validation of this process, we have uploaded the bim file of the preprocessed T1DGC genotype data used in the main analysis of our paper: `T1DGC_prepr/SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim`.
