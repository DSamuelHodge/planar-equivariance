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


def fetch_all(dest_dir: Path | None = None) -> Path:
    if dest_dir is None:
        dest_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "data" / "pdbs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for pdb_id, family, polymorph in CURATED_FIBRIL_PDBS:
        out = dest_dir / f"{pdb_id}.pdb"
        if out.exists() and out.stat().st_size > 1024:
            print(f"[cached] {pdb_id} ({family}/{polymorph}) -> {out.stat().st_size:,} B")
            continue
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        res = subprocess.run(["curl.exe", "-fsSL", "--max-time", "20", "-o", str(out), url], capture_output=True, text=True)
        if res.returncode != 0 or not out.exists() or out.stat().st_size < 1024:
            print(f"[FAIL]   {pdb_id}: {res.stderr.strip()}")
            if out.exists():
                out.unlink()
        else:
            print(f"[OK]     {pdb_id} ({family}/{polymorph}) -> {out.stat().st_size:,} B")
    return dest_dir


if __name__ == "__main__":
    fetch_all()
