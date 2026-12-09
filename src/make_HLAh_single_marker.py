#!/usr/bin/env python
"""Build a PLINK ped/map (+a1_allele) holding ONE HLAh binary marker for a
user-specified HLA haplotype (any number of constituent alleles).

Encoding/eligibility rules:
  - genotype = number of the individual's two chromosomes carrying the haplotype
    (2 -> "P P", 1 -> "P A", 0 -> "A A"); A1=P, A2=A.
  - only individuals whose BOTH haplotypes appear in --hap-tsv (i.e. complete at
    all 8 genes) are genotyped; everyone else in --ref-fam is set missing ("0 0").

  --alleles "C=07:01,B=08:01,DRB1=03:01,DQB1=02:01"   (order defines the marker name)
      -> HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hap-tsv", required=True)
    ap.add_argument("--ref-fam", required=True)
    ap.add_argument("--alleles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chr", default="6")
    ap.add_argument("--bp", default="31327661")
    args = ap.parse_args()

    spec = []
    for tok in args.alleles.split(","):
        g, a = tok.split("=")
        spec.append((g.strip(), a.strip()))
    name = "HLAh_" + "+".join("%s_%s" % (g, a.replace(":", "")) for g, a in spec)

    fam = [l.split()[:6] for l in open(args.ref_fam)]

    haps = {}
    with open(args.hap_tsv) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        i_iid, i_hap = header.index("IID"), header.index("hap_index")
        i_gene = {g: header.index("HLA_" + g) for g, _ in spec}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            carries = all(f[i_gene[g]] == a for g, a in spec)
            haps.setdefault(f[i_iid], {})[f[i_hap]] = carries

    usable = {iid: d["1"] + d["2"] for iid, d in haps.items() if "1" in d and "2" in d}

    with open(args.out + ".map", "w") as out:
        out.write("%s\t%s\t0\t%s\n" % (args.chr, name, args.bp))
    with open(args.out + ".a1_allele", "w") as out:
        out.write("%s\tP\n" % name)

    n_geno = n_carrier_chr = 0
    with open(args.out + ".ped", "w") as out:
        for fid, iid, pat, mat, sex, pheno in fam:
            if iid in usable:
                n_geno += 1
                c = usable[iid]
                n_carrier_chr += c
                g = "P P" if c == 2 else ("P A" if c == 1 else "A A")
            else:
                g = "0 0"
            out.write(" ".join([fid, iid, pat, mat, sex, pheno, g]) + "\n")

    print("marker            : %s" % name)
    print("fam individuals   : %d" % len(fam))
    print("genotyped / missing: %d / %d" % (n_geno, len(fam) - n_geno))
    print("carrier chromosomes: %d / %d  (freq %.6f)"
          % (n_carrier_chr, 2 * n_geno, n_carrier_chr / (2.0 * n_geno)))
    print("wrote: %s.{map,ped,a1_allele}" % args.out)


if __name__ == "__main__":
    main()
