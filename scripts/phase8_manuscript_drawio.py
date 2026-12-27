r"""Manuscript revisions of the draw.io Figures 1-2 (presentation only; revision 2026-12-23).

    python scripts/phase8_manuscript_drawio.py

Copies the archived sources ``results/phase8_hkpr/figures/architecture_src/*.drawio`` (never edited)
to ``results/phase8_hkpr/manuscript/figures/architecture_src/``, applies the label corrections listed
in ``EDITS`` and exports PDF, SVG and a 600-dpi PNG (4296 px at 7.16 in) to
``results/phase8_hkpr/manuscript/figures/main/`` with the draw.io desktop CLI. Every edit must match
exactly one label, otherwise the script stops.
"""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "results" / "phase8_hkpr" / "figures" / "architecture_src"
OUT = REPO / "results" / "phase8_hkpr" / "manuscript" / "figures"
EXE = Path.home() / "AppData" / "Local" / "Programs" / "draw.io" / "draw.io.exe"

EDITS: dict[str, list[tuple[str, str]]] = {
    "fig1_hkpr_architecture": [
        # training softmax runs over training destinations; ranking uses the full catalogue
        (r"listwise CE over \(\mathcal{C}\)", r"listwise CE over \(\mathcal{C}_{\mathrm{tr}}\)"),
        (r"catalogue \(\mathcal{C}\)", r"scored: \(\mathcal{C}\) (eval.)"),
        (
            r"\(s^{(\ell,h)}_m(c)=\)<br>\(\tilde q_c\cdot\tilde k_m/\sqrt{d_h}\)<br>no mask",
            r"\(s^{(\ell,h)}_m(c)=\)<br>\(\tilde q_c\cdot\tilde k_m/\sqrt{d_h}\)<br>no mask; pads off \(\mathcal{V}\)",
        ),
    ],
    "fig2_hkpr_mechanism": [
        (
            "(a) Standard: softmax discards the logit level",
            "(a) Standard: softmax is blind to a common offset",
        ),
        (
            r"\(\mathrm{softmax}_m(s+b_c)=\mathrm{softmax}_m(s)\)<br>\(\mathrm{LSE}_m(s+b_c)=\mathrm{LSE}_m(s)+b_c\)",
            r"\(\mathrm{softmax}_m(s+b_c)=\mathrm{softmax}_m(s)\)<br>\(\mathrm{LSE}_m(s+b_c)=\mathrm{LSE}_m(s)+b_c\)"
            r"<br>e.g. \(b_c=\langle\tilde q_c,b_K\rangle/\sqrt{d_h}\)",
        ),
        ("(f) Zero-initialised residual adapter", "(f) Zero-initialized residual adapter"),
    ],
}


def revise(name: str) -> Path:
    tree = ET.parse(SRC / f"{name}.drawio")
    cells = [c for c in tree.iter("mxCell") if c.get("value")]
    for old, new in EDITS[name]:
        hits = [c for c in cells if c.get("value") == old]
        if len(hits) != 1:
            raise RuntimeError(f"{name}: {len(hits)} labels match {old!r}")
        hits[0].set("value", new)
    dst = OUT / "architecture_src" / f"{name}.drawio"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=False)
    return dst


def export(src: Path, name: str) -> None:
    main = OUT / "main"
    main.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "svg", "pdf"):
        out = main / f"{name}.{fmt}"
        cmd = [str(EXE), "--export", "--format", fmt, "--crop", "--border", "6"]
        if fmt == "png":
            cmd += ["--width", "4296"]
        subprocess.run([*cmd, "--output", str(out), str(src)], check=True, capture_output=True)
        if not out.is_file():
            raise RuntimeError(f"draw.io did not write {out}")
    png = main / f"{name}.png"
    im = Image.open(png)
    im.load()
    im.save(png, dpi=(600, 600))
    print(f"exported {name}: {im.size[0]}x{im.size[1]} px")


def main() -> int:
    for name in EDITS:
        export(revise(name), name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
