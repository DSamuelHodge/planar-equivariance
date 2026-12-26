"""Download curated public cryo-EM amyloid fibril PDB files into benchmarks/data/pdbs/."""

from __future__ import annotations

import subprocess
from pathlib import Path

# Verified RCSB PDB IDs across 3 amyloid families (all cryo-EM, 2.3-4.4 A)
CURATED_FIBRIL_PDBS = [
    # alpha-synuclein polymorphs (8)
    ("6CU7", "alpha_syn", "rod"),
    ("6CU8", "alpha_syn", "twister"),
    ("6H6B", "alpha_syn", "wild_type"),
    ("6RT0", "alpha_syn", "polymorph_2a"),
    ("6RTB", "alpha_syn", "polymorph_2b"),
    ("6XYO", "alpha_syn", "msa_type_1"),
    ("6XYP", "alpha_syn", "msa_type_2"),
    ("6A6B", "alpha_syn", "fiber"),
    # Tau polymorphs (6)
    ("5O3L", "tau", "ad_phf"),
    ("5O3T", "tau", "ad_sf"),
    ("6GX5", "tau", "pick_narrow"),
    ("6NWP", "tau", "cte_type_1"),
    ("6NWQ", "tau", "cte_type_2"),
    ("6QJH", "tau", "heparin_snake"),
    # Abeta polymorphs (5)
    ("5OQV", "abeta", "abeta42_ls"),
    ("7Q4B", "abeta", "abeta42_type_1"),
    ("7Q4M", "abeta", "abeta42_type_2"),
    ("6W0O", "abeta", "abeta40_ad"),
    ("6SHS", "abeta", "abeta40_meningeal"),
]

# Expanded verified RCSB cryo-EM amyloid fibril atlas (resolution <= 4.2 A, pure single-protein fibrils)
# All titles verified via RCSB GraphQL API on 2026-12-26.
EXPANDED_FIBRIL_PDBS = CURATED_FIBRIL_PDBS + [
    # Additional alpha-synuclein polymorphs (14) -> 22 total
    ("8A4L", "alpha_syn", "lipidic_l2a"),
    ("8ADS", "alpha_syn", "lipidic_l2b"),
    ("8ADU", "alpha_syn", "lipidic_l1a"),
    ("8ADV", "alpha_syn", "lipidic_l1b"),
    ("8ADW", "alpha_syn", "lipidic_l1c"),
    ("8AEX", "alpha_syn", "lipidic_l3a"),
    ("8CYR", "alpha_syn", "spontaneous"),
    ("8ZLP", "alpha_syn", "wt_5a"),
    ("9RB3", "alpha_syn", "a53t_type1"),
    ("9RB6", "alpha_syn", "a53t_type2"),
    ("9RB7", "alpha_syn", "wt_type1"),
    ("9RBA", "alpha_syn", "wt_type4"),
    ("9RBB", "alpha_syn", "wt_type5"),
    ("6SST", "alpha_syn", "polymorph_2b_alt"),
    # Additional tau polymorphs (15) -> 21 total
    ("8OTI", "tau", "cte_type_3"),
    ("7P65", "tau", "psp"),
    ("7P66", "tau", "ggt_type_1"),
    ("7P67", "tau", "ggt_type_2"),
    ("7P68", "tau", "ggt_type_3"),
    ("7P6D", "tau", "agd_type_1"),
    ("7P6E", "tau", "agd_type_2"),
    ("8OTH", "tau", "kii_type_2"),
    ("8OTJ", "tau", "kii_phf"),
    ("7MKF", "tau", "prp_caa_phf"),
    ("7MKG", "tau", "prp_caa_sf"),
    ("9EO7", "tau", "v337m_phf"),
    ("9EO9", "tau", "v337m_sf"),
    ("9EOE", "tau", "v337m_tf"),
    ("9EOG", "tau", "r406w_phf"),
    # Additional Abeta polymorphs (13) -> 18 total
    ("8EZD", "abeta", "brain_abeta42_a"),
    ("8EZE", "abeta", "brain_abeta42_b"),
    ("8BG0", "abeta", "arctic_tetramer"),
    ("8BFZ", "abeta", "arctic_e22g"),
    ("8AZS", "abeta", "abeta42_type1_aq"),
    ("8AZT", "abeta", "abeta42_type2_aq"),
    ("8J47", "abeta", "arctic_abeta40"),
    ("8OVK", "abeta", "lipidic_abeta40_l1"),
    ("8OVM", "abeta", "lipidic_abeta40_l2"),
    ("8OWD", "abeta", "lipidic_abeta40_l3"),
    ("8SEJ", "abeta", "ds_abeta42_type1"),
    ("8SEK", "abeta", "ds_abeta40_type3a"),
    ("9IIO", "abeta", "abeta40_j_shape"),
    # TDP-43 pure amyloid fibrils (8)
    ("7KWZ", "tdp43", "lcd_fibril"),
    ("8QX9", "tdp43", "morph_1a"),
    ("8QXA", "tdp43", "morph_1b"),
    ("8QXB", "tdp43", "morph_2"),
    ("7PY2", "tdp43", "als_ftld"),
    ("8CG3", "tdp43", "ftld_typea_v1"),
    ("8CGG", "tdp43", "ftld_typea_v2"),
    ("8CGH", "tdp43", "ftld_typea_v3"),
    # IAPP / Amylin fibrils (12)
    ("6ZRF", "iapp", "wt_amylin"),
    ("6ZRQ", "iapp", "s20g_2pf"),
    ("6ZRR", "iapp", "s20g_3pf"),
    ("8AWT", "iapp", "s20g_lag_2pf_p"),
    ("8AZ0", "iapp", "s20g_growth_2pf_l"),
    ("8AZ1", "iapp", "s20g_growth_2pf_c"),
    ("8AZ2", "iapp", "s20g_growth_3pf_cu"),
    ("8AZ3", "iapp", "s20g_growth_4pf_cu"),
    ("8AZ4", "iapp", "s20g_plat_2pf_l"),
    ("8AZ5", "iapp", "s20g_plat_4pf_cu"),
    ("8AZ6", "iapp", "s20g_plat_4pf_lu"),
    ("8AZ7", "iapp", "s20g_plat_4pf_lj"),
]


def fetch_all(dest_dir: Path | None = None, expanded: bool = False) -> Path:
    if dest_dir is None:
        dest_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "data" / "pdbs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    entries = EXPANDED_FIBRIL_PDBS if expanded else CURATED_FIBRIL_PDBS
    ok = cached = fail = 0
    for pdb_id, family, polymorph in entries:
        out = dest_dir / f"{pdb_id}.pdb"
        if out.exists() and out.stat().st_size > 1024:
            cached += 1
            continue
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        res = subprocess.run(["curl.exe", "-fsSL", "--max-time", "20", "-o", str(out), url], capture_output=True, text=True)
        if res.returncode != 0 or not out.exists() or out.stat().st_size < 1024:
            fail += 1
            print(f"[FAIL]   {pdb_id}: {res.stderr.strip()}")
            if out.exists():
                out.unlink()
        else:
            ok += 1
            print(f"[OK]     {pdb_id} ({family}/{polymorph}) -> {out.stat().st_size:,} B")
    print(f"Summary: {ok} downloaded, {cached} cached, {fail} failed (total requested: {len(entries)})")
    return dest_dir


if __name__ == "__main__":
    import sys
    fetch_all(expanded="--expanded" in sys.argv)
