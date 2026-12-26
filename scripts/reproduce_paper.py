"""Single-command reproducibility driver for the planar-equivariance paper tables & figures.

Usage:
  python scripts/reproduce_paper.py --write-manifest     # snapshot pinned 81-PDB SHA-256 manifest
  python scripts/reproduce_paper.py --check              # fast integrity check of manifest + JSONs
  python scripts/reproduce_paper.py --figures            # generate 3 real data-driven SVG figures
  python scripts/reproduce_paper.py --run-cpu            # re-run CPU paper benchmarks (seeds pinned)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.fetch_phase3_pdbs import EXPANDED_FIBRIL_PDBS, fetch_all

MANIFEST_PATH = ROOT / "benchmarks" / "data" / "pdb_manifest.json"
PDB_DIR = ROOT / "benchmarks" / "data" / "pdbs"

PINNED_SEEDS = {
    "phase1_nonhermitian": [0],
    "phase2_chiral_knots": {"data_rng": [101, 202, 303], "train_seeds": [0, 1, 2]},
    "phase2_hardened_unknot": {"data_rng": [404], "train_seeds": [0, 1, 2]},
    "phase3_fibrils": {"cv_folds": 5, "fold_train_seeds": [0, 1, 2, 3, 4], "bootstrap_seed": 42, "n_boot": 10000},
    "phase3_ri_peptides": {"cv_folds": 5},
    "classical_suite": [0],
}

EXPECTED_RESULTS_JSONS = [
    "benchmarks/bench_phase1_nonhermitian.results.json",
    "benchmarks/bench_phase2_chiral_knots.results.json",
    "benchmarks/bench_phase2_hardened_unknot.results.json",
    "benchmarks/bench_phase3_fibrils.results.json",
    "benchmarks/bench_phase3_ri_peptides.results.json",
    "benchmarks/bench_classical_suite.results.json",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> None:
    if not (PDB_DIR / "6CU7.pdb").exists() or not (PDB_DIR / "8AZ7.pdb").exists():
        fetch_all(PDB_DIR, expanded=True)
    entries: List[Dict[str, object]] = []
    for pid, fam, poly in EXPANDED_FIBRIL_PDBS:
        p = PDB_DIR / f"{pid}.pdb"
        if not p.exists():
            raise FileNotFoundError(f"Missing PDB file: {p}")
        entries.append(
            {
                "pdb_id": pid,
                "family": fam,
                "polymorph": poly,
                "bytes": p.stat().st_size,
                "sha256": _sha256(p),
            }
        )
    manifest = {
        "schema_version": 1,
        "source": "https://files.rcsb.org/download/{PDB_ID}.pdb",
        "num_entries": len(entries),
        "expected_extracted_pdbs": 74,
        "expected_extracted_stacks": 136,
        "expected_rh_pdbs": ["6SHS", "7PY2", "8CG3", "8CGG", "8CGH", "8EZD"],
        "expected_rh_stacks": 8,
        "pinned_seeds": PINNED_SEEDS,
        "entries": entries,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote pinned manifest ({len(entries)} PDBs) to {MANIFEST_PATH}")


def check_reproducibility() -> int:
    ok = True
    print("=== 1. Pinned PDB Manifest Check ===")
    if not MANIFEST_PATH.exists():
        print(f"  [FAIL] Missing {MANIFEST_PATH}")
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    present = 0
    mismatches = 0
    for e in entries:
        p = PDB_DIR / f"{e['pdb_id']}.pdb"
        if p.exists():
            present += 1
            if _sha256(p) != e["sha256"]:
                print(f"  [FAIL] SHA-256 mismatch for {e['pdb_id']}")
                mismatches += 1
    print(f"  Manifest entries: {len(entries)} | Local PDBs verified: {present}/{len(entries)} | SHA mismatches: {mismatches}")
    if mismatches > 0:
        ok = False

    print("\n=== 2. Paper Results JSON Summary ===")
    for rel in EXPECTED_RESULTS_JSONS:
        p = ROOT / rel
        if not p.exists():
            print(f"  [FAIL] Missing {rel}")
            ok = False
        else:
            print(f"  [OK]   {rel} ({p.stat().st_size:,} B)")

    if ok:
        p1 = json.loads((ROOT / "benchmarks/bench_phase1_nonhermitian.results.json").read_text(encoding="utf-8"))
        p2 = json.loads((ROOT / "benchmarks/bench_phase2_chiral_knots.results.json").read_text(encoding="utf-8"))
        p2h = json.loads((ROOT / "benchmarks/bench_phase2_hardened_unknot.results.json").read_text(encoding="utf-8"))
        p3 = json.loads((ROOT / "benchmarks/bench_phase3_fibrils.results.json").read_text(encoding="utf-8"))
        p3b = json.loads((ROOT / "benchmarks/bench_phase3_ri_peptides.results.json").read_text(encoding="utf-8"))
        print("\n=== 3. Key Verified Metrics ===")
        gs_pass = sum(1 for r in p1["ground_state_recovery"] if r["pass"])
        print(f"  Phase 1 ground-state q recovery: {gs_pass}/{len(p1['ground_state_recovery'])} passed")
        print(f"  Phase 2 mirror error:            {p2['mirror_error']:.2e}")
        print(f"  Phase 2 Task (b) unit_circle R2: {p2['task_b_bundle_twist']['Kauffman q=unit_circle']['mean_r2']:.3f}")
        print(f"  Phase 2 Task (c-hard) learned:   {p2h['results']['Kauffman q=unit_circle']['mean_acc']*100:.1f}% vs SE(3) {p2h['results']['Local SE(3) (z-scored)']['mean_acc']*100:.1f}%")
        print(f"  Phase 3 Task A2 ({p3['num_pdbs']} PDBs / {p3['num_stacks']} stacks):")
        print(f"    SE(3) ext bundle MAE:          {p3['task_a2_twist_regression']['SE(3) only (ext bundle)']['mean_mae_deg']:.3f} deg/layer (R2={p3['task_a2_twist_regression']['SE(3) only (ext bundle)']['oof_r2']:.3f})")
        print(f"    Hybrid(ext) unit_circle MAE:   {p3['task_a2_twist_regression']['Hybrid(ext) + q=unit_circle']['mean_mae_deg']:.3f} deg/layer (R2={p3['task_a2_twist_regression']['Hybrid(ext) + q=unit_circle']['oof_r2']:.3f})")
        print(f"    Wilcoxon p (Hyb vs SE3 ext):   {p3['paired_significance']['a2_mae_hybrid_ext_minus_se3_ext']['p_wilcoxon']:.3e}")
        print(f"  Phase 3 Task B (6CU7 proxy):     SE(3) rho={p3b['results']['SE(3) only']['spearman']:+.3f} vs Kauffman rho={p3b['results']['Kauffman only (unit_circle)']['spearman']:+.3f}")
    return 0 if ok else 1


def run_cpu_suite() -> int:
    scripts = [
        [sys.executable, "-u", "benchmarks/bench_classical_suite.py"],
        [sys.executable, "-u", "benchmarks/bench_phase1_nonhermitian.py"],
        [sys.executable, "-u", "benchmarks/bench_phase2_chiral_knots.py"],
        [sys.executable, "-u", "benchmarks/bench_phase2_hardened_unknot.py"],
        [sys.executable, "-u", "benchmarks/bench_phase3_fibrils.py"],
        [sys.executable, "-u", "benchmarks/bench_phase3_ri_peptides.py"],
    ]
    for cmd in scripts:
        print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            return res.returncode
    return check_reproducibility()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce paper manifest, checks, benchmarks, and figures.")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--run-cpu", action="store_true")
    args = parser.parse_args()

    rc = 0
    if args.write_manifest:
        write_manifest()
    if args.run_cpu:
        rc = run_cpu_suite()
    if args.figures:
        res = subprocess.run([sys.executable, "-u", "scripts/generate_paper_figures.py"], cwd=ROOT)
        rc = rc or res.returncode
    if args.check or not any([args.write_manifest, args.check, args.figures, args.run_cpu]):
        rc = rc or check_reproducibility()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
