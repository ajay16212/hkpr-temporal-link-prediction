r"""Export the Phase 8 draw.io architecture figures to PDF, SVG and 600-dpi PNG.

For each ``figures/architecture_src/<name>.drawio`` this calls the draw.io desktop CLI::

    draw.io --export --format {png,svg,pdf} --crop --border 6 [--width 4296] --output figures/main/<name>.<ext>

The PNG is exported 4296 px wide, which is 600 dpi at the IEEE double-column width of 7.16 in,
:math:`4296 = 600 \times 7.16`. Its dpi metadata is then set to 600 with Pillow; the pixels are not
changed.

Usage: ``python scripts/phase8_export_drawio.py [--drawio PATH_TO_DRAWIO_EXE] [names ...]``
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results" / "phase8_hkpr" / "figures"
SRC, MAIN = FIG / "architecture_src", FIG / "main"
DEFAULT_EXE = Path.home() / "AppData" / "Local" / "Programs" / "draw.io" / "draw.io.exe"
NAMES = ("fig1_hkpr_architecture", "fig2_hkpr_mechanism")
PNG_WIDTH_PX = 4296  # 600 dpi x 7.16 in


def export(exe: Path, name: str) -> None:
    src = SRC / f"{name}.drawio"
    for fmt in ("png", "svg", "pdf"):
        out = MAIN / f"{name}.{fmt}"
        cmd = [str(exe), "--export", "--format", fmt, "--crop", "--border", "6"]
        if fmt == "png":
            cmd += ["--width", str(PNG_WIDTH_PX)]
        cmd += ["--output", str(out), str(src)]
        subprocess.run(cmd, check=True, capture_output=True)
        if not out.is_file():
            raise RuntimeError(f"draw.io did not write {out}")
    png = MAIN / f"{name}.png"
    im = Image.open(png)
    im.load()
    im.save(png, dpi=(600, 600))
    print(f"exported {name}: png {im.size[0]}x{im.size[1]} px")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drawio", type=Path, default=DEFAULT_EXE)
    ap.add_argument("names", nargs="*", default=list(NAMES))
    a = ap.parse_args()
    MAIN.mkdir(parents=True, exist_ok=True)
    for n in a.names:
        export(a.drawio, n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
