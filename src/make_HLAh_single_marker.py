#!/usr/bin/env python
"""Build a PLINK ped/map (+a1_allele) holding ONE HLAh binary marker for a
user-specified HLA haplotype (any number of constituent alleles).

Encoding/eligibility rules:
  - genotype = number of the individual's two chromosomes carrying the haplotype
    (2 -> "P P", 1 -> "P A", 0 -> "A A"); A1=P, A2=A.
  - only individuals whose BOTH haplotypes appear in --hap-tsv (i.e. complete at
    every gene the panel has) are genotyped; everyone else in --ref-fam is set
    missing ("0 0").

  --alleles "C=07:01,B=08:01,DRB1=03:01,DQB1=02:01"   (order defines the marker name)
      -> HLAh_C_0701+B_0801+DRB1_0301+DQB1_0201
      ("C*07:01,B*08:01,..." is accepted as well.)

Checks before writing anything:
  - every gene in --alleles is a gene of the panel (a column of --hap-tsv);
  - every allele occurs on at least one chromosome in --hap-tsv;
  - at least one chromosome carries the whole haplotype.

Position: --bp if given; otherwise the midpoint of the base-pair range of
--ref-bim (the reference panel the marker will be merged into). The position is
an assigned value, not the location of a variant.
"""
import argparse
import sys


def parse_alleles(text):
    spec = []
    for tok in text.split(","):
        tok = tok.strip()
        sep = "=" if "=" in tok else ("*" if "*" in tok else None)
        if sep is None:
            sys.exit("ERROR: cannot parse '%s' in --alleles; use <gene>=<allele>, "
                     "e.g. C=07:01" % tok)
        g, a = (x.strip() for x in tok.split(sep, 1))
        if g.upper().startswith("HLA-"):
            g = g[len("HLA-"):]
        spec.append((g, a))
    genes = [g for g, _ in spec]
    dup = sorted(set(g for g in genes if genes.count(g) > 1))
    if dup:
        sys.exit("ERROR: gene given more than once in --alleles: %s" % ", ".join(dup))
    return spec


def bim_midpoint(path):
    chroms, bps = set(), []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if f:
                chroms.add(f[0])
                bps.append(int(f[3]))
    if not bps:
        sys.exit("ERROR: no markers in %s" % path)
    return (min(bps) + max(bps)) // 2, min(bps), max(bps), chroms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hap-tsv", required=True)
    ap.add_argument("--ref-fam", required=True)
    ap.add_argument("--alleles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-bim", default=None,
                    help="reference panel .bim; the marker is placed at the midpoint "
                         "of its base-pair range unless --bp is given")
    ap.add_argument("--chr", default="6")
    ap.add_argument("--bp", default=None)
    args = ap.parse_args()

    spec = parse_alleles(args.alleles)
    name = "HLAh_" + "+".join("%s_%s" % (g, a.replace(":", "")) for g, a in spec)

    if args.bp is not None:
        bp = args.bp
    elif args.ref_bim is not None:
        mid, lo, hi, chroms = bim_midpoint(args.ref_bim)
        if chroms != {args.chr}:
            sys.exit("ERROR: %s has chromosome(s) %s, but --chr is %s"
                     % (args.ref_bim, ",".join(sorted(chroms)), args.chr))
        bp = str(mid)
        print("position          : %s:%s (midpoint of %d-%d in %s)"
              % (args.chr, bp, lo, hi, args.ref_bim))
    else:
        sys.exit("ERROR: give --ref-bim (the panel the marker will be merged into) "
                 "or --bp")

    fam = [l.split()[:6] for l in open(args.ref_fam)]

    haps = {}
    observed = {}            # gene -> set of alleles seen on complete chromosomes
    with open(args.hap_tsv) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        panel_genes = [h[len("HLA_"):] for h in header if h.startswith("HLA_")]
        absent = [g for g, _ in spec if g not in panel_genes]
        if absent:
            sys.exit("ERROR: gene(s) %s not in this reference panel; it has: %s"
                     % (", ".join(absent), ", ".join(panel_genes)))
        i_iid, i_hap = header.index("IID"), header.index("hap_index")
        i_gene = {g: header.index("HLA_" + g) for g, _ in spec}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            for g, _ in spec:
                observed.setdefault(g, set()).add(f[i_gene[g]])
            carries = all(f[i_gene[g]] == a for g, a in spec)
            haps.setdefault(f[i_iid], {})[f[i_hap]] = carries

    unseen = [(g, a) for g, a in spec if a not in observed.get(g, set())]
    if unseen:
        msg = ["ERROR: allele(s) not found on any chromosome in %s:" % args.hap_tsv]
        for g, a in unseen:
            alls = sorted(observed.get(g, set()))
            msg.append("  %s*%s  (%s alleles here, e.g. %s)"
                       % (g, a, g, ", ".join(alls[:8]) if alls else "none"))
        sys.exit("\n".join(msg))

    usable = {iid: d["1"] + d["2"] for iid, d in haps.items() if "1" in d and "2" in d}

    n_geno = n_carrier_chr = 0
    ped_rows = []
    for fid, iid, pat, mat, sex, pheno in fam:
        if iid in usable:
            n_geno += 1
            c = usable[iid]
            n_carrier_chr += c
            g = "P P" if c == 2 else ("P A" if c == 1 else "A A")
        else:
            g = "0 0"
        ped_rows.append(" ".join([fid, iid, pat, mat, sex, pheno, g]))

    if n_geno == 0:
        sys.exit("ERROR: no individual in %s has both chromosomes in %s; check that "
                 "the IIDs match" % (args.ref_fam, args.hap_tsv))
    if n_carrier_chr == 0 or n_carrier_chr == 2 * n_geno:
        sys.exit("ERROR: %d of %d genotyped chromosomes carry %s; the marker would be "
                 "monomorphic" % (n_carrier_chr, 2 * n_geno,
                                  "-".join("%s*%s" % s for s in spec)))

    with open(args.out + ".map", "w") as out:
        out.write("%s\t%s\t0\t%s\n" % (args.chr, name, bp))
    with open(args.out + ".a1_allele", "w") as out:
        out.write("%s\tP\n" % name)
    with open(args.out + ".ped", "w") as out:
        for row in ped_rows:
            out.write(row + "\n")

    print("marker            : %s" % name)
    print("fam individuals   : %d" % len(fam))
    print("genotyped / missing: %d / %d" % (n_geno, len(fam) - n_geno))
    print("carrier chromosomes: %d / %d  (freq %.6f)"
          % (n_carrier_chr, 2 * n_geno, n_carrier_chr / (2.0 * n_geno)))
    print("wrote: %s.{map,ped,a1_allele}" % args.out)


if __name__ == "__main__":
    main()
