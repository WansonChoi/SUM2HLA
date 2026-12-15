#!/usr/bin/env python
"""Extract classical HLA allele haplotypes from a Beagle .bgl.phased file.

Usage:
  extract_HLA_haplotypes.py --bgl FILE --out-prefix PREFIX --field {1-field|2-field}
                            [--keep FILE]

Each individual occupies two consecutive phased haplotype columns (hap1/hap2).
For each (individual, haplotype, gene) we read which HLA marker is "P":
  - exactly 1 "P"  -> that allele (2-field: HLA_A_0201 -> "02:01"; 1-field: HLA_A_01 -> "01")
  - 0   "P"        -> "NA"  (allele dropped by MAF filtering during panel build)
  - >=2 "P"        -> phasing glitch; the whole individual is excluded

Genes: only the eight classical genes below are read, and only those that have
at least one marker of the requested field in the file. A panel that lacks some
of them (e.g., the 1000 Genomes panel distributed with CookHLA has only A, B, C,
DQB1, and DRB1) gets one column per gene it has. Other HLA genes in the file
(e.g., DRB3/4/5, which are absent from many haplotypes) are ignored.

--keep FILE : whitespace-delimited; column 2 (IID), or column 1 if only one column.
              Only these individuals are written. Outputs:
                PREFIX.<field>.tsv
                PREFIX.<field>.excluded_samples
"""
import argparse
import sys

CLASSICAL_GENES = ["A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"]

# field -> (numeric code length, function turning the code into an allele string)
FIELD_SPEC = {
    "1-field": (2, lambda code: code),                       # "01"   -> "01"
    "2-field": (4, lambda code: code[:2] + ":" + code[2:]),  # "0201" -> "02:01"
}


def read_keep(path):
    keep = set()
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            keep.add(f[1] if len(f) > 1 else f[0])
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bgl", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--field", required=True, choices=sorted(FIELD_SPEC))
    ap.add_argument("--keep", default=None)
    args = ap.parse_args()

    code_len, code_to_allele = FIELD_SPEC[args.field]
    out_tsv = "%s.%s.tsv" % (args.out_prefix, args.field)
    out_excl = "%s.%s.excluded_samples" % (args.out_prefix, args.field)
    keep = read_keep(args.keep) if args.keep else None

    id_tokens = None
    markers = {g: [] for g in CLASSICAL_GENES}   # gene -> list of (allele_str, data_array)
    other_genes = set()                          # HLA genes in the file that we do not read

    with open(args.bgl) as fh:
        for line in fh:
            tok = line.rstrip("\n").split()
            if not tok:
                continue
            tag = tok[0]
            if tag == "I" and tok[1] == "id":
                id_tokens = tok[2:]
                continue
            if tag != "M":
                continue
            name = tok[1]
            if not name.startswith("HLA_"):
                continue
            parts = name.split("_")        # HLA, GENE, CODE
            if len(parts) != 3:
                continue
            gene, code = parts[1], parts[2]
            if len(code) != code_len:      # keep only markers of the requested field
                continue
            if gene not in markers:
                other_genes.add(gene)
                continue
            markers[gene].append((code_to_allele(code), tok[2:]))

    if id_tokens is None:
        sys.exit("ERROR: no 'I id' row found")

    genes = [g for g in CLASSICAL_GENES if markers[g]]
    if not genes:
        sys.exit("ERROR: no %s classical HLA allele markers (e.g. HLA_A_%s) found"
                 % (args.field, "0201" if code_len == 4 else "02"))

    n_data = len(id_tokens)
    if n_data % 2 != 0:
        sys.exit("ERROR: odd number of haplotype columns: %d" % n_data)
    n_indiv = n_data // 2

    out_rows = []          # (IID, hap_index, [alleles per gene])
    excl_events = []       # (IID, hap_index, gene, n_present, alleles)
    excluded_iids = set()
    n_kept_indiv = 0
    seen_keep = set()

    for p in range(n_indiv):
        c1, c2 = 2 * p, 2 * p + 1
        iid = id_tokens[c1]
        if id_tokens[c2] != iid:
            sys.exit("ERROR: paired columns disagree on IID at pair %d: %s vs %s"
                     % (p, iid, id_tokens[c2]))
        if keep is not None:
            if iid not in keep:
                continue
            seen_keep.add(iid)

        indiv_rows = []
        indiv_bad = False
        for hap_index, col in ((1, c1), (2, c2)):
            alleles = []
            for g in genes:
                present = [al for al, arr in markers[g] if arr[col] == "P"]
                if len(present) == 1:
                    alleles.append(present[0])
                else:
                    alleles.append("NA")
                    if len(present) >= 2:
                        indiv_bad = True
                        excl_events.append((iid, hap_index, g, len(present),
                                            ";".join(present)))
            indiv_rows.append((iid, hap_index, alleles))

        if indiv_bad:
            excluded_iids.add(iid)
        else:
            n_kept_indiv += 1
            out_rows.extend(indiv_rows)

    with open(out_tsv, "w") as out:
        out.write("IID\thap_index\t" + "\t".join("HLA_" + g for g in genes) + "\n")
        for iid, hap_index, alleles in out_rows:
            out.write("%s\t%d\t%s\n" % (iid, hap_index, "\t".join(alleles)))

    with open(out_excl, "w") as out:
        out.write("IID\thap_index\tgene\tn_present\talleles_present\n")
        for iid, hap_index, g, n, als in excl_events:
            out.write("%s\t%d\t%s\t%d\t%s\n" % (iid, hap_index, g, n, als))

    print("[%s] genes: %s" % (args.field, " ".join(genes)))
    missing_genes = [g for g in CLASSICAL_GENES if g not in genes]
    if missing_genes:
        print("       not in this panel: %s" % " ".join(missing_genes))
    if other_genes:
        print("       ignored (not one of the 8 classical genes): %s"
              % " ".join(sorted(other_genes)))
    print("[%s] kept %d individuals (%d data rows), excluded %d"
          % (args.field, n_kept_indiv, len(out_rows), len(excluded_iids)))
    if keep is not None:
        missing = keep - seen_keep
        print("       --keep: %d requested, %d found in bgl, %d missing"
              % (len(keep), len(seen_keep), len(missing)))
        if missing:
            print("       missing examples: %s" % ", ".join(sorted(missing)[:5]))
    print("       -> %s" % out_tsv)
    print("       -> %s" % out_excl)


if __name__ == "__main__":
    main()
