#!/usr/bin/env python
"""From HLAhaplotypes.*.{1,2}-field.tsv produce, per file:

  *.complete.tsv : haplotype rows (hap1/hap2 treated independently) with NO "NA"
                   in any gene column of the input (the genes the panel has; 8 for
                   T1DGC), plus an aggregated `haplotype` string.
  *.complete.frq : unique haplotype strings with count and frequency, count-desc.

Haplotype string format: "A*02:01-B*07:02-C*07:02-...-DRB1*15:01"
(1-field uses the bare group, e.g. "A*02-B*07-...").

Also prints a state summary: #complete haps, #unique haplotypes, and how many
unique haplotypes are singletons / doubletons / etc.

Usage:
  summarize_HLA_haplotypes.py FILE.tsv [FILE.tsv ...]

FILE.tsv is an output of extract_HLA_haplotypes.py. The outputs are written next
to each input file.
"""
import argparse
import os
import sys
from collections import Counter


def process(path):
    base = path[:-len(".tsv")]
    out_tsv = base + ".complete.tsv"
    out_frq = base + ".complete.frq"

    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        GENES = [h[len("HLA_"):] for h in header if h.startswith("HLA_")]
        if not GENES:
            sys.exit("ERROR: no HLA_<gene> columns in %s" % path)
        gene_idx = [header.index("HLA_" + g) for g in GENES]
        i_iid, i_hap = header.index("IID"), header.index("hap_index")

        complete = []          # (iid, hap_index, [alleles], hap_string)
        n_total = n_drop = 0
        for line in fh:
            f = line.rstrip("\n").split("\t")
            n_total += 1
            alleles = [f[j] for j in gene_idx]
            if "NA" in alleles:
                n_drop += 1
                continue
            hap = "-".join("%s*%s" % (g, a) for g, a in zip(GENES, alleles))
            complete.append((f[i_iid], f[i_hap], alleles, hap))

    if not complete:
        sys.exit("ERROR: %s has no chromosome without NA in %s"
                 % (path, ", ".join(GENES)))

    with open(out_tsv, "w") as out:
        out.write("IID\thap_index\t" + "\t".join("HLA_" + g for g in GENES)
                  + "\thaplotype\n")
        for iid, hap_i, alleles, hapstr in complete:
            out.write("%s\t%s\t%s\t%s\n"
                      % (iid, hap_i, "\t".join(alleles), hapstr))

    counts = Counter(h for _, _, _, h in complete)
    n_complete = len(complete)
    with open(out_frq, "w") as out:
        out.write("haplotype\tcount\tfreq\n")
        for hap, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            out.write("%s\t%d\t%.6g\n" % (hap, c, c / n_complete))

    # state summary
    by_count = Counter(counts.values())   # count value -> how many unique haps have it
    singles = by_count.get(1, 0)
    doubles = by_count.get(2, 0)
    le2 = singles + doubles
    n_unique = len(counts)
    print("%-42s complete=%d (dropped %d/%d w/ NA)  unique=%d"
          % (os.path.basename(path), n_complete, n_drop, n_total, n_unique))
    print("    singletons=%d (%.1f%%)  doubletons=%d  count<=2=%d (%.1f%% of unique)"
          % (singles, 100 * singles / n_unique, doubles, le2,
             100 * le2 / n_unique))
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    print("    top: " + " | ".join("%s x%d" % (h, c) for h, c in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="+",
                    help="HLAhaplotypes.<...>.<field>.tsv from extract_HLA_haplotypes.py")
    args = ap.parse_args()

    paths = [p for p in args.tsv if ".complete." not in p]
    if not paths:
        sys.exit("no input tsv found")
    for p in paths:
        process(p)


if __name__ == "__main__":
    main()
