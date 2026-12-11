"""CLI script to generate Phase 5 publication panels (Panels 01-06, PNG + PDF)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex_quant.reporting import generate_all_phase5_panels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 5 publication panels (01-06).")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "phase5")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    generated = generate_all_phase5_panels(repo_root=REPO_ROOT, output_dir=args.output_dir, dpi=args.dpi)
    for stem, (png_p, pdf_p) in generated.items():
        print(f"{stem}: {png_p} ({png_p.stat().st_size} bytes), {pdf_p} ({pdf_p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
