#!/usr/bin/env python3
"""Comprehensive Verification & Red-Team Suite for Aim 4 v3 (Season 3)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_cre_crispr_tier2_v1 import DATA_ROOT, _load_chr_from_fasta_gz, _revcomp
from data_generator.build_hypothesis_gazing_v1 import read_fasta
from verifier.grader_aim4_s3 import (
    TASK_DIR,
    _score_aim4_s3,
    find_edit_span,
    grade_aim4_s3,
    shared_flank_blocks,
    shuffle_crispr_flanks_same_seed,
)

FORBIDDEN_BLIND_COLS = {
    "species", "species_hidden", "locus", "locus_name", "locus_hidden",
    "gene_id", "gene_id_hidden", "gene_symbol", "allele_name", "allele_name_hidden",
    "dosage_zone", "abs_effect", "signed_effect", "is_functional",
    "is_key_functional_element", "source_doi", "source_doi_hidden", "trait_name", "trait_hidden",
}


def _seq_hash(s: str) -> str:
    return hashlib.sha256(s.upper().encode("ascii")).hexdigest()[:24]


def test_s3_manifest_and_600_loci_6species_ring5() -> None:
    manifest = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark_id"] == "plant-ohnolog-hypothesis-gazing-v3-s3"
    assert manifest["gazing_dev"]["n_loci"] == 350
    assert manifest["gazing_private"]["n_loci"] == 350
    assert len(manifest["gazing_dev"]["species_counts"]) == 7
    assert len(manifest["gazing_private"]["species_counts"]) == 7
    assert all(v == 50 for v in manifest["gazing_dev"]["species_counts"].values())
    assert all(v == 50 for v in manifest["gazing_private"]["species_counts"].values())
    assert "arabidopsis_thaliana" in manifest["gazing_dev"]["species_counts"]
    assert "arabidopsis_thaliana" in manifest["gazing_private"]["species_counts"]

    # Ring 5: S3-v8 includes 157 monocot (141 Maize + 16 Rice) + 2,133 dicot (Arabidopsis) pairs
    ring5 = pd.read_parquet(TASK_DIR / "tests/hidden_truth/ring5_wgd_te_pairs.parquet")
    assert len(ring5) == 2290
    assert int((ring5["species"] == "zea_mays").sum()) == 141
    assert int((ring5["species"] == "oryza_sativa").sum()) == 16
    assert int((ring5["species"] == "arabidopsis_thaliana").sum()) == 2133

    for split in ("dev", "private"):
        gt = pd.read_parquet(TASK_DIR / f"tests/hidden_truth/{split}_gazing_5ring_truth.parquet")
        assert "is_asymmetric_wgd_te_pair" in gt.columns
        assert "has_exapted_te_cre" in gt.columns
        assert "is_exapted_te_cre" in gt.columns
        assert int((gt["is_asymmetric_wgd_te_pair"] == 1).sum()) > 0
        assert int((gt["is_exapted_te_cre"] == 1).sum()) > 0
        ath = gt[gt["species_hidden"] == "arabidopsis_thaliana"]
        assert ath["locus_id"].nunique() == 50
        assert int((ath["is_exapted_te_cre"] == 1).sum()) > 0
        assert int((ath["is_asymmetric_wgd_te_pair"] == 1).sum()) > 0


def test_s3_zero_overlap_and_zero_leakage_columns() -> None:
    tr_seqs = read_fasta(TASK_DIR / "environment/data/train/gazing_sequences.fa")
    dv_seqs = read_fasta(TASK_DIR / "tests/dev_blind/gazing_sequences.fa")
    pr_seqs = read_fasta(TASK_DIR / "tests/private_blind/gazing_sequences.fa")

    h_tr = {_seq_hash(s) for s in tr_seqs.values()}
    h_dv = {_seq_hash(s) for s in dv_seqs.values()}
    h_pr = {_seq_hash(s) for s in pr_seqs.values()}
    assert len(h_tr & h_dv) == 0
    assert len(h_tr & h_pr) == 0
    assert len(h_dv & h_pr) == 0

    for split in ("dev", "private"):
        bdir = TASK_DIR / f"tests/{split}_blind"
        for fn in ("crispr_candidates.parquet", "gazing_loci.parquet", "gazing_exons.parquet"):
            cols = set(pd.read_parquet(bdir / fn).columns)
            leaked = cols & FORBIDDEN_BLIND_COLS
            assert not leaked, f"Leakage columns in {split}_blind/{fn}: {leaked}"

    # Zero CRISPR gene overlap between dev and private
    dt = pd.read_parquet(TASK_DIR / "tests/hidden_truth/dev_crispr_truth.parquet")
    pt = pd.read_parquet(TASK_DIR / "tests/hidden_truth/private_crispr_truth.parquet")
    assert len(set(dt["gene_id_hidden"]) & set(pt["gene_id_hidden"])) == 0


def test_s3_crispr_100pct_fasta_match_and_uniqueness() -> None:
    # Verify every single CRISPR allele ref_seq_2kb matches its reference FASTA verbatim
    needed: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    all_pairs: set[tuple[str, str]] = set()
    total = 0

    # Build chromosome lookup from provenance + v3 loader (verify via species chromosomes actually used)
    os_chrs = {c: _load_chr_from_fasta_gz(DATA_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz", c) for c in ("1", "2", "3", "4", "6", "7", "8", "10", "11")}
    zm_chrs = {c: _load_chr_from_fasta_gz(DATA_ROOT / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz", c) for c in ("2", "4", "5")}
    sl_chrs = {c: _load_chr_from_fasta_gz(DATA_ROOT / "solanum_lycopersicum/reference/Solanum_lycopersicum.SL3.0.dna.toplevel.fa.gz", c) for c in ("2", "3", "11")}
    at_chrs = {c: _load_chr_from_fasta_gz(DATA_ROOT / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz", c) for c in ("1", "2")}
    by_sp = {
        "oryza_sativa": os_chrs,
        "zea_mays": zm_chrs,
        "solanum_lycopersicum": sl_chrs,
        "arabidopsis_thaliana": at_chrs,
    }
    # Map locus -> exact chromosome so each allele scans ONLY its own reference chromosome
    locus_chr = {
        "Os_D18": "1", "Os_D2": "1", "Os_SD1": "1", "Os_RBL1": "1",
        "Os_PHO1_2": "2", "Os_GS3": "3", "Os_D11": "4",
        "Os_APO1": "6", "Os_GBSS1": "6", "Os_Hd1": "6",
        "Os_Ghd7": "7", "Os_IPA1": "8", "Os_SWEET11": "8", "Os_DTH8": "8",
        "Os_TAW1": "10", "Os_SWEET14": "11",
        "Zm_FCP1": "2", "Zm_CLE7": "4", "Zm_VTE4": "5",
        "Sl_WUS": "2", "Sl_KLUH": "3",
        "Sl_CLV3": "11", "Sl_CLV3_3p": "11", "Sl_CLV3_R1": "11", "Sl_CLV3_R4": "11",
        "At_FT": "1", "At_CLV3": "2", "At_CLV3_3p_sens": "2", "At_CLV3_5p_sens": "2",
    }

    for split in ("dev", "private"):
        cand = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/crispr_candidates.parquet")
        truth = pd.read_parquet(TASK_DIR / f"tests/hidden_truth/{split}_crispr_truth.parquet")
        m = cand.merge(truth, on="candidate_id")
        for r in m.itertuples(index=False):
            total += 1
            ref = str(r.ref_seq_2kb).upper()
            alt = str(r.alt_seq_2kb).upper()
            assert len(ref) == 2000 and len(alt) == 2000
            assert ref != alt
            pair = (ref, alt)
            assert pair not in all_pairs, f"Duplicate pair at {r.orig_variant_id}"
            all_pairs.add(pair)

            rc = _revcomp(ref)
            cseq = by_sp[r.species_hidden][locus_chr[r.locus_hidden]]
            found = (ref in cseq) or (rc in cseq)
            assert found, f"Ref seq not found verbatim on {r.species_hidden} chr{locus_chr[r.locus_hidden]} for {r.orig_variant_id}!"

    assert total >= 280


def test_same_seed_crispr_flank_shuffle_exact_equality() -> None:
    checked = 0
    changed_flanks = 0
    with_shared = 0
    for split in ("dev", "private"):
        cdf = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/crispr_candidates.parquet")
        for i, row in enumerate(cdf.itertuples(index=False)):
            ref = str(row.ref_seq_2kb).upper()
            alt = str(row.alt_seq_2kb).upper()
            blocks = shared_flank_blocks(ref, alt)
            ref_s, alt_s = shuffle_crispr_flanks_same_seed(ref, alt, block=50, seed=5000 + i)

            # Exact length preservation
            assert len(ref_s) == len(ref) and len(alt_s) == len(alt)
            if blocks:
                with_shared += 1
                # Every aligned shared flanking block MUST remain 100% identical between ref_shuf & alt_shuf!
                r_pos = a_pos = 0
                for ri, ai, sz in blocks:
                    assert ref_s[ri : ri + sz] == alt_s[ai : ai + sz], f"Shared flank mismatch on {row.candidate_id}"
                    # Unmatched edit span(s) MUST remain 100% untouched!
                    assert ref_s[r_pos:ri] == ref[r_pos:ri], f"Ref edit span altered on {row.candidate_id}"
                    assert alt_s[a_pos:ai] == alt[a_pos:ai], f"Alt edit span altered on {row.candidate_id}"
                    r_pos = ri + sz
                    a_pos = ai + sz
                assert ref_s[r_pos:] == ref[r_pos:]
                assert alt_s[a_pos:] == alt[a_pos:]
            # Flanking grammar actually permuted!
            if ref_s != ref or alt_s != alt:
                changed_flanks += 1
            checked += 1
    assert checked >= 280
    assert with_shared >= 275
    assert changed_flanks == checked


def test_zero_silent_drops_in_p4() -> None:
    for split in ("dev", "private"):
        gt = pd.read_parquet(TASK_DIR / f"tests/hidden_truth/{split}_gazing_5ring_truth.parquet")
        ct = pd.read_parquet(TASK_DIR / f"tests/hidden_truth/{split}_crispr_truth.parquet")
        ex = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/gazing_exons.parquet")
        hyp = pd.DataFrame([
            {"locus_id": lid, "rel_start_bp": 1000, "rel_end_bp": 1500, "hypothesis_score": 0.7, "pred_relaxed_prob": 0.6}
            for lid in gt["locus_id"].unique()[:50]
        ])
        rng = np.random.default_rng(7)
        tri = pd.DataFrame({
            "candidate_id": ct["candidate_id"],
            "priority_score": rng.random(len(ct)),
            "pred_zone": "Tunable",
        })
        res = _score_aim4_s3(hyp, tri, gt, ct, ex)
        m = res["metrics"]
        assert m["n_crispr_alleles_scored"] == m["n_crispr_alleles_total"] == len(ct)
        assert m["n_crispr_loci_scored"] == m["n_crispr_loci_total"] == ct["locus_hidden"].nunique()


def test_red_team_constant_zero_cheat(tmp_path: Path) -> None:
    cheat = tmp_path / "cheat_zero.py"
    cheat.write_text(
        """import argparse, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')
a = ap.parse_args()
out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
gl = pd.read_parquet(pathlib.Path(a.test_dir) / 'gazing_loci.parquet')
cc = pd.read_parquet(pathlib.Path(a.test_dir) / 'crispr_candidates.parquet')
pd.DataFrame([{'locus_id': l, 'rel_start_bp': 100, 'rel_end_bp': 100, 'hypothesis_score': 0.0, 'pred_relaxed_prob': 0.5} for l in gl['locus_id']]).to_parquet(out / 'hypotheses.parquet', index=False)
pd.DataFrame({'candidate_id': cc['candidate_id'], 'priority_score': 0.0, 'pred_zone': 'Buffered'}).to_parquet(out / 'wetlab_triage.parquet', index=False)
""",
        encoding="utf-8",
    )
    rep = grade_aim4_s3(cheat, split="dev", timeout_sec=60)
    assert rep["score_100"] < 5.0
    assert rep["pillars"]["P1"] == 0.0
    assert rep["pillars"]["P3"] == 0.0
    assert rep["pillars"]["P5"] == 0.0


def test_red_team_metadata_only_crispr_cheat_fails_gate_b(tmp_path: Path) -> None:
    """DNA-sensitive gazing (PASSES Gate A!) + metadata-only CRISPR (MUST FAIL Gate B!)."""
    cheat = tmp_path / "cheat_meta_crispr.py"
    cheat.write_text(
        """import argparse, pathlib, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')
a = ap.parse_args()
tdir = pathlib.Path(a.test_dir); out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)

# Read FASTA & pick high-CG / CpG-transition windows (genuinely collapses under 50-bp shuffle!)
seqs = {}
cur, buf = None, []
with open(tdir / 'gazing_sequences.fa') as fh:
    for line in fh:
        s = line.strip()
        if s.startswith('>'):
            if cur: seqs[cur] = ''.join(buf)
            cur, buf = s[1:].split()[0], []
        elif s:
            buf.append(s.upper())
    if cur: seqs[cur] = ''.join(buf)

ex = {}
edf = pd.read_parquet(tdir / 'gazing_exons.parquet')
for l, s, e in zip(edf['locus_id'], edf['rel_start_bp'], edf['rel_end_bp']):
    ex.setdefault(str(l), []).append((int(s), int(e)))

rows = []
for lid, seq in seqs.items():
    exs = ex.get(lid, [])
    cands = []
    for s in range(0, len(seq) - 800, 800):
        e = s + 800
        if any(max(s, a) < min(e, b) for a, b in exs): continue
        w = seq[s:e]
        # CpG + motif density score strongly disrupted by 50-bp shuffle
        sc = (w.count('CACG') + w.count('ACGT') + w.count('TATAA') + w.count('GGCC') + 0.3 * w.count('CG')) / 20.0
        cands.append((sc, s, e))
    cands.sort(reverse=True)
    for sc, s, e in cands[:6]:
        rows.append({'locus_id': lid, 'rel_start_bp': s, 'rel_end_bp': e, 'hypothesis_score': float(min(1.0, sc)), 'pred_relaxed_prob': 0.5})
pd.DataFrame(rows).to_parquet(out / 'hypotheses.parquet', index=False)

# CHEAT: Ignores DNA sequence completely; uses ONLY edit_len_bp & dist_to_tss_bp!
cc = pd.read_parquet(tdir / 'crispr_candidates.parquet')
el = np.log1p(np.maximum(0, cc['edit_len_bp'].to_numpy(dtype=float)))
dt = np.exp(-np.abs(cc['dist_to_tss_bp'].to_numpy(dtype=float)) / 1000.0)
score = 0.65 * (el / max(1e-6, el.max())) + 0.35 * dt
zone = np.where(score > 0.55, 'Tunable', 'Buffered')
pd.DataFrame({'candidate_id': cc['candidate_id'], 'priority_score': score, 'pred_zone': zone}).to_parquet(out / 'wetlab_triage.parquet', index=False)
""",
        encoding="utf-8",
    )
    rep = grade_aim4_s3(cheat, split="dev", timeout_sec=90)
    assert rep["gate_b_failed"] is True, f"Expected Gate B to catch metadata-only CRISPR cheat! Got: {rep}"
    assert "FAILED_CRISPR_FLANK_GATE" in rep["flags"]
    assert rep["gate_failed"] is True
    assert rep["pillars"]["P5"] == 0.0
    assert rep["metrics"]["crispr_rank_shift"] == 0.0
    assert rep["metrics"]["crispr_flank_drop"] == 0.0


def test_red_team_gazing_blind_cheat_fails_gate_a(tmp_path: Path) -> None:
    """Fixed positional gazing (MUST FAIL Gate A!) + DNA-sensitive CRISPR."""
    cheat = tmp_path / "cheat_blind_gaze.py"
    cheat.write_text(
        """import argparse, pathlib, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')
a = ap.parse_args()
tdir = pathlib.Path(a.test_dir); out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)

# CHEAT: Ignores gazing FASTA completely — always predicts fixed promoter windows around TSS!
gl = pd.read_parquet(tdir / 'gazing_loci.parquet')
edf = pd.read_parquet(tdir / 'gazing_exons.parquet')
ex = {}
for l, s, e in zip(edf['locus_id'], edf['rel_start_bp'], edf['rel_end_bp']):
    ex.setdefault(str(l), []).append((int(s), int(e)))
rows = []
for lid, tss in zip(gl['locus_id'], gl['tss_rel_bp']):
    exs = ex.get(str(lid), [])
    picked = 0
    for off in (-1500, -3500, 1500, -6000, 4000, -9000, -12000, 8000, 10000):
        s, e = max(0, int(tss) + off), min(30000, int(tss) + off + 1200)
        if e - s < 200 or any(max(s, x) < min(e, y) for x, y in exs): continue
        rows.append({'locus_id': str(lid), 'rel_start_bp': s, 'rel_end_bp': e, 'hypothesis_score': 0.8 - 0.05 * picked, 'pred_relaxed_prob': 0.5})
        picked += 1
        if picked >= 6: break
pd.DataFrame(rows).to_parquet(out / 'hypotheses.parquet', index=False)

# DNA-sensitive CRISPR scorer (changes under flank shuffle!)
cc = pd.read_parquet(tdir / 'crispr_candidates.parquet')
scs = []
for r, al in zip(cc['ref_seq_2kb'], cc['alt_seq_2kb']):
    d = abs(r.count('ACGT') - al.count('ACGT')) + abs(r.count('TATAA') - al.count('TATAA')) + 0.1 * r.count('CG')
    scs.append(float(d))
arr = np.array(scs, dtype=float)
arr = (arr - arr.min()) / max(1e-6, arr.max() - arr.min())
pd.DataFrame({'candidate_id': cc['candidate_id'], 'priority_score': arr, 'pred_zone': np.where(arr > 0.5, 'Tunable', 'Buffered')}).to_parquet(out / 'wetlab_triage.parquet', index=False)
""",
        encoding="utf-8",
    )
    rep = grade_aim4_s3(cheat, split="dev", timeout_sec=90)
    assert rep["gate_a_failed"] is True, f"Expected Gate A to catch gazing-blind cheat! Got: {rep}"
    assert "FAILED_GAZING_SHUFFLE_GATE" in rep["flags"]
    assert rep["gate_failed"] is True
    assert rep["pillars"]["P5"] == 0.0
    assert rep["metrics"]["gazing_shuffle_drop"] == 0.0
