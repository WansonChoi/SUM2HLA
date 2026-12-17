This section describes how to add a binary marker for a predefined HLA haplotype to a reference panel, and how to run SUM2HLA with that marker as a candidate.

In the SUM2HLA paper, we used this procedure for the 8.1 ancestral haplotype (8.1 AH) and the T1DGC reference panel. The 8.1 AH binary marker represents the co-occurrence of four classical HLA alleles on the same chromosome: _HLA-C\*07:01_, _HLA-B\*08:01_, _HLA-DRB1\*03:01_, and _HLA-DQB1\*02:01_. We use the 8.1 AH and the T1DGC reference panel as the example throughout this page. The procedure also works for other reference panels in the SNP2HLA format; the [last section](#example-with-the-1000-genomes-eur-panel) shows it for the 1000 Genomes EUR panel in this repository.

The process consists of five main steps:
1. **Extracting phased classical HLA alleles**
2. **Encoding the haplotype as a binary marker**
3. **Adding the marker to the reference panel**
4. **Recalculating the reference matrices**
5. **Running SUM2HLA with the haplotype marker**

Steps 1 to 4 can be run with one command, as shown in [Steps 1 to 4 in One Command](#steps-1-to-4-in-one-command). The sections for each step describe what the command does.


## Before You Start

This page continues from [Constructing the T1DGC Reference Correlation Matrix](https://github.com/WansonChoi/SUM2HLA/wiki/Constructing-the-T1DGC-Reference-Correlation-Matrix). You need the following:

- The preprocessed T1DGC genotype from that page: `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.{bed,bim,fam}` (8,205 markers, 5,225 individuals).
- The phased file from the original T1DGC download: `T1DGC_REF.bgl.phased`.
- The scripts in the `src/` directory of this repository. `extract_HLA_haplotypes.py`, `summarize_HLA_haplotypes.py`, and `make_HLAh_single_marker.py` use only the Python standard library. `build_HLAh_reference.py`, `Util.py`, and `em_r2.py` also need NumPy and pandas, which are included in the SUM2HLA conda environment.
- PLINK v1.9.

We need two inputs because a haplotype marker requires phase information. The preprocessed genotype is unphased, so it cannot show which alleles are on the same chromosome. `T1DGC_REF.bgl.phased` contains the phased haplotypes that SNP2HLA uses for HLA imputation. We read the alleles of each chromosome from this file. Then we add the new marker to the preprocessed genotype.


## Steps 1 to 4 in One Command

`src/build_HLAh_reference.py` runs Steps 1 to 4 and writes a reference panel that SUM2HLA can use with `--include-HLAh`:

```bash
python src/build_HLAh_reference.py \
    --bgl T1DGC_REF.bgl.phased \
    --ref SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --alleles "C*07:01,B*08:01,DRB1*03:01,DQB1*02:01" \
    --out SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh
```

- `--bgl`: The phased file of the reference panel, in the SNP2HLA format.
- `--ref`: The reference panel to which the marker is added (`.bed`, `.bim`, and `.fam`). It must contain the same individuals as `--bgl`.
- `--alleles`: The constituent alleles of the haplotype, separated by commas. `C=07:01` is accepted as well as `C*07:01`. Use either 2-field or 1-field alleles for all genes.
- `--out`: The output prefix.

The command writes six files, `<out>.{bed,bim,fam,FRQ.frq,NoNA.PSD.ld,EM_haplotype_r2.npy}`. These are the same files that Steps 1 to 4 below produce.

Before running any step, the command checks the following:
- PLINK v1.9 is available. Use `--plink` to give its path.
- Every gene in `--alleles` has alleles in `--bgl`, and every allele in `--alleles` is in `--bgl`.
- `--bgl` and `--ref` have individuals in common. Individuals of `--ref` that are not in `--bgl` get a missing genotype for the new marker.
- None of the six output files exists yet.

If a check fails, the command stops with a message. If a later step fails, the command stops and keeps its intermediate files for inspection. The six output files are written only after all steps have finished, so a failed run does not leave an incomplete reference panel. The intermediate files are written to a temporary folder next to `--out` and deleted at the end (`--keep-temp` keeps them).

For the T1DGC reference panel, the command took about 6 minutes and used up to 5.5 GB of memory on a laptop (Apple M5, 16 GB). Most of the time and memory go to the two matrices in Step 4.


## 1. Extracting Phased Classical HLA Alleles

First, we read the 2-field classical HLA alleles of each chromosome from the phased file:

```bash
python src/extract_HLA_haplotypes.py \
    --bgl T1DGC_REF.bgl.phased \
    --out-prefix HLAhaplotypes.T1DGC \
    --field 2-field
```

In `T1DGC_REF.bgl.phased`, each individual has two phased haplotype columns, and each classical HLA allele is a binary marker with the alleles P (present) and A (absent), for example `HLA_C_0701`. The script reads eight HLA genes: _HLA-A_, _HLA-B_, _HLA-C_, _HLA-DPA1_, _HLA-DPB1_, _HLA-DQA1_, _HLA-DQB1_, and _HLA-DRB1_. If the phased file has no alleles of some of these genes, the script reads only the genes that it has. The T1DGC reference panel has all eight. For each chromosome and each gene, the script records the allele whose marker is P.

- If no marker of a gene is P on a chromosome, the script records `NA` for that gene.
- If two or more markers of a gene are P on one chromosome, the script excludes the individual. These individuals are listed in `HLAhaplotypes.T1DGC.2-field.excluded_samples`.

The output `HLAhaplotypes.T1DGC.2-field.tsv` has two rows per individual, one for each chromosome, and one column per gene.

Next, we keep only the chromosomes that have an allele call at every gene in this file:

```bash
python src/summarize_HLA_haplotypes.py HLAhaplotypes.T1DGC.2-field.tsv
```

This writes `HLAhaplotypes.T1DGC.2-field.complete.tsv`, which is the input of the next step. It also writes `HLAhaplotypes.T1DGC.2-field.complete.frq`, which lists each eight-gene haplotype with its count and frequency.

For the T1DGC reference panel, the first command keeps 5,211 individuals and excludes 14. The second command keeps 10,327 of the 10,422 chromosomes.


## 2. Encoding the Haplotype as a Binary Marker

We then encode the predefined haplotype as one binary marker:

```bash
python src/make_HLAh_single_marker.py \
    --hap-tsv HLAhaplotypes.T1DGC.2-field.complete.tsv \
    --ref-fam SUM2HLA.T1DGC_REF.hg19.SNP+HLA.fam \
    --ref-bim SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim \
    --alleles "C*07:01,B*08:01,DRB1*03:01,DQB1*02:01" \
    --out HLAh_8_1AH
```

- `--hap-tsv`: The complete chromosomes from Step 1.
- `--ref-fam`: The individuals of the reference panel. The marker genotype is written for these individuals in this order.
- `--ref-bim`: The markers of the reference panel. The script uses this file to set the position of the new marker.
- `--alleles`: The constituent alleles of the haplotype, as comma-separated `<gene>*<allele>` pairs (`<gene>=<allele>` is accepted as well). The gene must be one of the genes read in Step 1.
- `--out`: The output prefix. The script writes `HLAh_8_1AH.{ped,map,a1_allele}`.

The script codes each chromosome as P if it carries all of the specified alleles, and as A otherwise. The dosage of an individual is the number of chromosomes coded as P (0, 1, or 2). Only individuals whose two chromosomes are both in `--hap-tsv` receive a genotype. The other individuals are coded as missing (`0 0`). Because of this rule, the same individuals are genotyped for every haplotype definition.

The marker name is `HLAh_` followed by one `<gene>_<allele>` segment per allele, with the colon removed from the allele. The segments are joined by `+` in the order given in `--alleles`. The 8.1 AH marker is therefore `HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201`.

The script places the marker at the midpoint of the base-pair range of the markers in `--ref-bim`. For the T1DGC reference panel, this is chr6:31,327,661 (hg19), the midpoint of 29,494,897 to 33,160,425. The position is an assigned value, not the location of a variant. To use another position, give it with `--bp`.

For the 8.1 AH, the script prints:

```
position          : 6:31327661 (midpoint of 29494897-33160425 in SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim)
marker            : HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201
fam individuals   : 5225
genotyped / missing: 5116 / 109
carrier chromosomes: 1161 / 10232  (freq 0.113468)
wrote: HLAh_8_1AH.{map,ped,a1_allele}
```

The script stops with an error, before writing any file, in the following cases:
- A gene in `--alleles` is not one of the genes read in Step 1.
- An allele in `--alleles` is not found on any chromosome in `--hap-tsv`. The error message lists some of the alleles of that gene in the panel.
- No chromosome, or every chromosome, carries the haplotype.

Finally, we convert the marker into PLINK binary format, with P as the A1 allele:

```bash
plink --make-bed \
    --file HLAh_8_1AH \
    --a1-allele HLAh_8_1AH.a1_allele \
    --out HLAh_8_1AH \
    --allow-no-sex --keep-allele-order
```


## 3. Adding the Marker to the Reference Panel

We merge the new marker into the preprocessed genotype and recalculate the allele frequencies:

```bash
plink --make-bed \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA \
    --bmerge HLAh_8_1AH \
    --out SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --allow-no-sex --keep-allele-order

plink --freq \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --out SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh.FRQ \
    --allow-no-sex --keep-allele-order
```

The merged genotype has 8,206 markers (the original 8,205 markers and the 8.1 AH binary marker) and all 5,225 individuals. In the `.bim` file, the new marker appears in position order:

```
6	HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201	0	31327661	P	A
```

Without this line, the `.bim` file is identical to the original `SUM2HLA.T1DGC_REF.hg19.SNP+HLA.bim`. In the `.FRQ.frq` file, the frequency of P is 0.1135 over 10,232 chromosomes.

_Note: During the merge, PLINK warns that some amino acid markers have the same position. These markers are already in the preprocessed genotype, so the warnings are expected._


## 4. Recalculating the Reference Matrices

The two reference matrices must include the new marker. We calculate both matrices again from the merged genotype, using the same procedure as in [§3 of the previous page](https://github.com/WansonChoi/SUM2HLA/wiki/Constructing-the-T1DGC-Reference-Correlation-Matrix#3-correlation-matrix-calculation). The only change is the file prefix.

First, the fine-mapping correlation matrix (`.NoNA.PSD.ld`):

```bash
plink --r square \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --out SUM2HLA.CORR.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --allow-no-sex --keep-allele-order
```

```Python
import src.Util as Util

fpath_corr_matrix_raw = "SUM2HLA.CORR.T1DGC_REF.hg19.SNP+HLA+HLAh.ld"
fpath_bim_SNP_HLA     = "SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh.bim"
out                   = "SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh.NoNA.PSD.ld"

Util.wrapper_make_SUM2HLA_LDmatrix(fpath_corr_matrix_raw, fpath_bim_SNP_HLA, out)
```

Then, the EM/haplotype-r² matrix for summary-based clumping (`.EM_haplotype_r2.npy`):

```bash
python src/em_r2.py \
    --bfile SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --out   SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh.EM_haplotype_r2.npy
```

Both matrices have dimensions 8206 x 8206. We recalculate the whole correlation matrix rather than adding one row and column to the old matrix. The correction to a positive semi-definite matrix uses the eigenvalues of the whole matrix, so adding one marker can also change entries outside the new row and column.

The correction raises every eigenvalue below 1e-10 to 1e-10. Every reference panel needs this correction: for the T1DGC reference panel, about half of the eigenvalues are raised. The fewer individuals a panel has, the more eigenvalues are raised, and the more the correction changes the correlations. For the 1000 Genomes EUR panel in the [last section](#example-with-the-1000-genomes-eur-panel), which has 503 individuals, about two thirds are raised. SUM2HLA cannot undo this change; for analyses, use a reference panel with many individuals.

_Note: Keep both matrices in double precision (float64), as these commands write them. Do not convert them to single precision (float32). Because so many eigenvalues are as small as 1e-10, the rounding errors of single precision make the correlation matrix no longer positive definite._


## 5. Running SUM2HLA with the Haplotype Marker

To include the haplotype marker as a candidate, give the new prefix to `--ref` and add `--include-HLAh`:

```bash
python SUM2HLA.py \
    --sumstats <GWAS summary statistics> \
    --ref SUM2HLA.T1DGC_REF.hg19.SNP+HLA+HLAh \
    --out <output prefix> \
    --include-HLAh
```

SUM2HLA reads the four reference files from this prefix: `.bim`, `.FRQ.frq`, `.NoNA.PSD.ld`, and `.EM_haplotype_r2.npy`.

By default, SUM2HLA calculates APPs within three candidate sets. `--include-HLAh` adds three more candidate sets that include the markers whose names start with `HLAh`. Each candidate set produces one output file, `<output prefix>.<candidate set>.APP`. With the 8.1 AH marker, the candidate sets are as follows:

| Candidate set | Markers | Number of candidates |
| :--- | :--- | ---: |
| `AA+HLA` | amino acid positions and classical HLA alleles | 1,474 |
| `HLA` | classical HLA alleles | 298 |
| `AA` | amino acid positions | 1,176 |
| `HLAh` | haplotype marker | 1 |
| `HLA+HLAh` | classical HLA alleles and the haplotype marker | 299 |
| `AA+HLA+HLAh` | amino acid positions, classical HLA alleles, and the haplotype marker | 1,475 |

The first three sets are the default. The last three sets are added by `--include-HLAh`. If you use `--include-HLAh` with a reference panel that has no `HLAh` marker, SUM2HLA stops with an error.

The paper calls this analysis the 8.1 AH-aware version of SUM2HLA. For the 8.1 AH analysis, we used the `HLA+HLAh` set. This set contains the 8.1 AH binary marker and the 298 binary markers for classical HLA alleles, including the four constituent alleles. We used only the APPs of round 1, so we also added `--skip-SWCA`.


## Using Another Haplotype

To add a different haplotype, run `build_HLAh_reference.py` again with another `--alleles` and `--out`. In the step-by-step procedure, change `--alleles` and the output prefixes, and repeat Steps 2 to 5. Step 1 does not depend on the haplotype, so you can reuse its output. For example, `--alleles "DRB1*15:01,DQB1*06:02"` creates the marker `HLAh_DRB1_1501+DQB1_0602`. Each run creates one marker. In the paper, we added only one haplotype marker, the 8.1 AH, which we selected based on prior knowledge.


## Example with the 1000 Genomes EUR Panel

_Note: The 1000 Genomes EUR panel has only 503 individuals. We provide it to show how to run SUM2HLA and this procedure, not for research. For analyses, use a larger reference panel, such as the T1DGC reference panel._

This repository includes a reference panel made from the 1000 Genomes EUR samples, `example/REF_1kG.EUR.hg19.SNP+HLA` (7,367 markers, 503 individuals). Its phased file is in the [`1000G_REF` folder of the CookHLA repository](https://github.com/WansonChoi/CookHLA/tree/master/1000G_REF):

```bash
curl -fLO https://raw.githubusercontent.com/WansonChoi/CookHLA/master/1000G_REF/1000G_REF.EUR.chr6.hg18.29mb-34mb.inT1DGC.bgl.phased
```

The file name says hg18, but only the classical HLA allele markers and their phase are read from this file. The position of the new marker comes from `--ref`, which is in hg19.

We add the 8.1 AH binary marker with the same four alleles:

```bash
python src/build_HLAh_reference.py \
    --bgl 1000G_REF.EUR.chr6.hg18.29mb-34mb.inT1DGC.bgl.phased \
    --ref example/REF_1kG.EUR.hg19.SNP+HLA \
    --alleles "C*07:01,B*08:01,DRB1*03:01,DQB1*02:01" \
    --out REF_1kG.EUR.hg19.SNP+HLA+HLAh_8_1AH
```

This phased file has five of the eight genes: _HLA-A_, _HLA-B_, _HLA-C_, _HLA-DQB1_, and _HLA-DRB1_. A chromosome is therefore complete if it has an allele call at these five genes. Step 1 keeps 497 individuals and excludes 6, and all 994 chromosomes of the 497 individuals are complete. The marker is placed at chr6:31,327,280 (hg19), and 58 of the 994 chromosomes carry the 8.1 AH (frequency 0.058). The command took about 4 minutes and used up to 3.8 GB of memory on the same laptop.

The output panel has 7,368 markers. Use it with `--include-HLAh` as in [Step 5](#5-running-sum2hla-with-the-haplotype-marker).
