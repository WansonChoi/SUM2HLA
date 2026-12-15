#!/usr/bin/env python
"""Add one HLA-haplotype (HLAh) binary marker to a SUM2HLA reference panel and
build everything SUM2HLA needs to use the new panel with --include-HLAh.

Usage:
  python src/build_HLAh_reference.py \\
      --bgl   <SNP2HLA panel>.bgl.phased \\
      --ref   <SUM2HLA reference prefix> \\
      --alleles "C*07:01,B*08:01,DRB1*03:01,DQB1*02:01" \\
      --out   <output prefix>

Inputs:
  --bgl      phased Beagle file of the panel in SNP2HLA format (the phase of the
             HLA alleles is only in this file).
  --ref      the SUM2HLA reference panel (PLINK .bed/.bim/.fam) the marker is
             added to. Its individuals must be the individuals of --bgl.
  --alleles  the haplotype, one allele per gene; "C*07:01" and "C=07:01" are both
             accepted. Use either all 2-field or all 1-field alleles.

Outputs (ready to use as `SUM2HLA.py --ref <out> --include-HLAh`):
  <out>.bed/.bim/.fam          the panel with the HLAh marker added
  <out>.FRQ.frq                allele frequencies (plink --freq)
  <out>.NoNA.PSD.ld            the corrected correlation matrix (text, full
                               double precision; do not reduce it to single
                               precision, which breaks positive definiteness)
  <out>.EM_haplotype_r2.npy    the EM haplotype r^2 matrix used for clumping

Steps (the same as on the wiki page "Adding an HLA haplotype marker"):
  1. extract_HLA_haplotypes.py   alleles of each chromosome, from --bgl
  2. summarize_HLA_haplotypes.py chromosomes with an allele at every gene the
                                 panel has
  3. make_HLAh_single_marker.py  the marker (P/A per chromosome), placed at the
                                 midpoint of the --ref base-pair range
  4. plink                       marker .bed, merge into --ref, --freq, --r square
  5. Util.wrapper_make_SUM2HLA_LDmatrix   NA -> 0, diagonal 1, eigenvalues below
                                 1e-10 raised to 1e-10
  6. em_r2.py                    EM haplotype r^2 matrix

Checks done before any of the steps run:
  - PLINK 1.9 is available (--plink, default: `plink` on PATH);
  - every gene in --alleles is one of the eight classical genes and has alleles
    in --bgl, and every allele is a marker of --bgl;
  - --bgl and --ref share individuals (IIDs);
  - the marker is not already in --ref, and no output file already exists.
Step 3 then stops if an allele is on no chromosome that has all genes typed, or
if no chromosome (or every chromosome) carries the whole haplotype.

Intermediate files go to a temporary folder next to --out and are removed at the
end (--keep-temp keeps them). The six outputs are moved to <out>.* only after
all steps have finished, so a failed run leaves no partial reference behind.

Requires: PLINK 1.9, numpy, pandas (the SUM2HLA conda environment). On a laptop
the 8,206-marker T1DGC panel took about 6 minutes and at most 5.5 GB of memory,
and the 7,368-marker 1000 Genomes EUR panel about 4 minutes and 3.8 GB; nearly
all of it is steps 5 and 6.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from extract_HLA_haplotypes import CLASSICAL_GENES          # noqa: E402
from make_HLAh_single_marker import parse_alleles           # noqa: E402

OUT_SUFFIXES = [".bed", ".bim", ".fam", ".FRQ.frq", ".NoNA.PSD.ld",
                ".EM_haplotype_r2.npy"]
T0 = time.time()


def log(msg):
    print("[%s +%4.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, msg),
          flush=True)


def die(msg):
    sys.exit("ERROR: " + msg)


# ---------------------------------------------------------------- checks

def allele_field(spec):
    fields = set()
    for g, a in spec:
        if re.fullmatch(r"\d\d:\d\d", a):
            fields.add("2-field")
        elif re.fullmatch(r"\d\d", a):
            fields.add("1-field")
        else:
            die("cannot read allele '%s*%s'; use 2-field (e.g. C*07:01) or 1-field "
                "(e.g. C*07) names" % (g, a))
    if len(fields) > 1:
        die("--alleles mixes 1-field and 2-field alleles; use one resolution")
    return fields.pop()


def check_plink(plink):
    path = shutil.which(plink)
    if path is None:
        die("PLINK not found ('%s'); install PLINK 1.9 or give its path with "
            "--plink" % plink)
    out = subprocess.run([path, "--version"], capture_output=True, text=True)
    version = (out.stdout or out.stderr).strip().splitlines()[0] if (
        out.stdout or out.stderr) else ""
    if not version.startswith("PLINK v1.9"):
        die("%s reports '%s'; this script needs PLINK 1.9 (it uses --r square "
            "and --a1-allele)" % (path, version))
    return path, version


def scan_bgl(path, field):
    """Return (set of IIDs, {gene: set of allele codes of the requested field})."""
    code_len = 4 if field == "2-field" else 2
    iids, codes = None, {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("I id"):
                iids = set(line.split()[2::2])
                continue
            if not line.startswith("M "):
                continue
            name = line.split(None, 2)[1]
            parts = name.split("_")
            if len(parts) == 3 and parts[0] == "HLA" and len(parts[2]) == code_len:
                codes.setdefault(parts[1], set()).add(parts[2])
    if iids is None:
        die("no 'I id' row in %s; is it a Beagle .bgl.phased file?" % path)
    return iids, codes


def read_ref(prefix):
    for ext in (".bed", ".bim", ".fam"):
        if not os.path.exists(prefix + ext):
            die("reference file not found: %s%s" % (prefix, ext))
    with open(prefix + ".fam") as fh:
        fam_iids = [l.split()[1] for l in fh if l.strip()]
    names, chroms = set(), set()
    with open(prefix + ".bim") as fh:
        for l in fh:
            f = l.split()
            if f:
                chroms.add(f[0])
                names.add(f[1])
    if len(chroms) != 1:
        die("%s.bim has markers on several chromosomes (%s); the reference must be "
            "one chromosome" % (prefix, ",".join(sorted(chroms))))
    return fam_iids, names, chroms.pop()


def check_inputs(args):
    spec = parse_alleles(args.alleles)
    field = allele_field(spec)
    marker = "HLAh_" + "+".join("%s_%s" % (g, a.replace(":", "")) for g, a in spec)

    ref = args.ref
    if os.path.abspath(args.out) == os.path.abspath(ref):
        die("--out is the same as --ref; choose another output prefix")
    existing = [args.out + s for s in OUT_SUFFIXES if os.path.exists(args.out + s)]
    if existing:
        die("output file(s) already exist: %s; remove them or choose another --out"
            % ", ".join(existing))
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if not os.path.isdir(out_dir):
        die("output folder does not exist: %s" % out_dir)

    plink, plink_version = check_plink(args.plink)

    fam_iids, ref_markers, chrom = read_ref(ref)
    if marker in ref_markers:
        die("%s is already in %s.bim" % (marker, ref))

    if not os.path.exists(args.bgl):
        die("phased file not found: %s" % args.bgl)
    log("reading %s" % args.bgl)
    bgl_iids, bgl_codes = scan_bgl(args.bgl, field)

    panel_genes = [g for g in CLASSICAL_GENES if bgl_codes.get(g)]
    problems = []
    for g, a in spec:
        if g not in CLASSICAL_GENES:
            problems.append("%s is not one of the eight classical genes read here "
                            "(%s)" % (g, ", ".join(CLASSICAL_GENES)))
        elif g not in panel_genes:
            problems.append("gene %s has no %s alleles in this panel; genes here: %s"
                            % (g, field, ", ".join(panel_genes) or "none"))
        elif a.replace(":", "") not in bgl_codes[g]:
            have = sorted(bgl_codes[g])
            if field == "2-field":
                have = [c[:2] + ":" + c[2:] for c in have]
            problems.append("%s*%s is not in this panel (%d %s alleles here, e.g. %s)"
                            % (g, a, len(have), g, ", ".join(have[:8])))
    if problems:
        die("the requested haplotype cannot be built from %s:\n  %s"
            % (args.bgl, "\n  ".join(problems)))

    shared = sum(1 for i in fam_iids if i in bgl_iids)
    if shared == 0:
        die("no individual of %s.fam is in %s; the two files must describe the "
            "same individuals" % (ref, args.bgl))

    log("PLINK            : %s (%s)" % (plink, plink_version))
    log("haplotype        : %s  (%s)" % (" ".join("%s*%s" % s for s in spec), field))
    log("marker name      : %s" % marker)
    log("genes in panel   : %s" % " ".join(panel_genes))
    log("individuals      : %d in %s.fam, %d in %s, %d in both"
        % (len(fam_iids), ref, len(bgl_iids), args.bgl, shared))
    if shared < len(fam_iids):
        log("note             : %d individuals of %s.fam are not in the phased file; "
            "their marker genotype will be missing" % (len(fam_iids) - shared, ref))
    return spec, field, marker, plink, chrom, len(ref_markers), len(fam_iids)


# ---------------------------------------------------------------- steps

def run(cmd, step, tmp, quiet=False, plink_log=None):
    """quiet: hide the command's output (PLINK prints many harmless warnings,
    e.g. amino acid markers sharing a position) and show its end only on failure."""
    log(step)
    res = subprocess.run(cmd, capture_output=quiet, text=True)
    if res.returncode != 0:
        if plink_log and os.path.exists(plink_log):
            with open(plink_log) as fh:
                tail = fh.read().splitlines()[-15:]
        else:
            tail = ((res.stdout or "") + (res.stderr or "")).splitlines()[-15:]
        if tail:
            print("\n".join("    | " + l for l in tail), file=sys.stderr)
        die("step failed: %s\n  intermediate files are kept in %s" % (step, tmp))


def count_lines(path):
    with open(path) as fh:
        return sum(1 for _ in fh)


def main():
    ap = argparse.ArgumentParser(
        description="Add one HLA-haplotype binary marker to a SUM2HLA reference "
                    "panel and build its LD matrices.")
    ap.add_argument("--bgl", required=True,
                    help="phased Beagle file of the panel (SNP2HLA format)")
    ap.add_argument("--ref", required=True,
                    help="SUM2HLA reference prefix (.bed/.bim/.fam) to add the "
                         "marker to")
    ap.add_argument("--alleles", required=True,
                    help='e.g. "C*07:01,B*08:01,DRB1*03:01,DQB1*02:01"')
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--plink", default="plink", help="PLINK 1.9 executable")
    ap.add_argument("--keep-temp", action="store_true",
                    help="keep the intermediate files")
    args = ap.parse_args()

    spec, field, marker, plink, chrom, n_ref_markers, n_fam = check_inputs(args)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    tmp = tempfile.mkdtemp(prefix=os.path.basename(args.out) + ".tmp_", dir=out_dir)
    log("intermediate files: %s" % tmp)
    py = sys.executable
    hap = os.path.join(tmp, "HLAhaplotypes")
    mk = os.path.join(tmp, "HLAh")
    merged = os.path.join(tmp, "merged")
    corr = os.path.join(tmp, "CORR")
    pl_opts = ["--allow-no-sex", "--keep-allele-order"]

    run([py, os.path.join(HERE, "extract_HLA_haplotypes.py"), "--bgl", args.bgl,
         "--out-prefix", hap, "--field", field],
        "step 1/6: alleles of each chromosome", tmp)
    run([py, os.path.join(HERE, "summarize_HLA_haplotypes.py"),
         "%s.%s.tsv" % (hap, field)],
        "step 2/6: chromosomes with every gene typed", tmp)
    run([py, os.path.join(HERE, "make_HLAh_single_marker.py"),
         "--hap-tsv", "%s.%s.complete.tsv" % (hap, field),
         "--ref-fam", args.ref + ".fam", "--ref-bim", args.ref + ".bim",
         "--chr", chrom, "--alleles", args.alleles, "--out", mk],
        "step 3/6: the HLAh marker", tmp)

    run([plink, "--make-bed", "--file", mk, "--a1-allele", mk + ".a1_allele",
         "--out", mk] + pl_opts,
        "step 4/6: plink - marker .bed", tmp, quiet=True, plink_log=mk + ".log")
    run([plink, "--make-bed", "--bfile", args.ref, "--bmerge", mk,
         "--out", merged] + pl_opts,
        "step 4/6: plink - merge into the reference", tmp, quiet=True,
        plink_log=merged + ".log")
    n_bim, n_fam_m = count_lines(merged + ".bim"), count_lines(merged + ".fam")
    if n_bim != n_ref_markers + 1 or n_fam_m != n_fam:
        die("merged panel has %d markers and %d individuals; expected %d and %d\n"
            "  intermediate files are kept in %s"
            % (n_bim, n_fam_m, n_ref_markers + 1, n_fam, tmp))
    run([plink, "--freq", "--bfile", merged, "--out", merged + ".FRQ"] + pl_opts,
        "step 4/6: plink - allele frequencies", tmp, quiet=True,
        plink_log=merged + ".FRQ.log")
    run([plink, "--r", "square", "--bfile", merged, "--out", corr] + pl_opts,
        "step 4/6: plink - correlation matrix (--r square)", tmp, quiet=True,
        plink_log=corr + ".log")

    # Steps 5 and 6 each run as a separate program, so the memory one uses is
    # released before the next starts.
    psd_code = ("import sys; sys.path.insert(0, sys.argv[1]); import Util; "
                "Util.wrapper_make_SUM2HLA_LDmatrix(sys.argv[2], sys.argv[3], "
                "sys.argv[4])")
    run([py, "-c", psd_code, HERE, corr + ".ld", merged + ".bim",
         merged + ".NoNA.PSD.ld"],
        "step 5/6: corrected correlation matrix (.NoNA.PSD.ld)", tmp)
    os.remove(corr + ".ld")                     # the raw matrix is no longer needed

    run([py, os.path.join(HERE, "em_r2.py"), "--bfile", merged,
         "--out", merged + ".EM_haplotype_r2.npy"],
        "step 6/6: EM haplotype r^2 matrix", tmp)

    for s in OUT_SUFFIXES:
        os.replace(merged + s, args.out + s)
    if args.keep_temp:
        log("intermediate files kept in %s" % tmp)
    else:
        shutil.rmtree(tmp)

    log("done. SUM2HLA reference with %s:" % marker)
    for s in OUT_SUFFIXES:
        log("  %-60s %8.1f MB" % (args.out + s, os.path.getsize(args.out + s) / 1e6))
    log("use it with: python SUM2HLA.py --sumstats <file> --ref %s --out <prefix> "
        "--include-HLAh" % args.out)


if __name__ == "__main__":
    main()
