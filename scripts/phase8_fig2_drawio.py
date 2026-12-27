r"""Generate Figure 2 (HKPR mechanism, mathematical detail) as an editable draw.io file.

Figure 1 shows *where* HKPR attaches to CRAFT-R; this figure shows *what* it computes. Every
statement was checked against the frozen implementation ``scripts/phase8_hkpr.py`` (``log_kernel``,
``hkpr_features``, ``add_hkpr_modules``, ``scores_from_cache``) and ``scripts/phase7_repr.py``
(``_fit_median_gap``).

Mathematics shown (``V`` = valid history positions, ``s_m`` = recomputed logits held fixed):

* (standard identities, not claimed as contributions) softmax shift invariance :math:`\mathrm{softmax}_m(s+b)=\mathrm{softmax}_m(s)`, while
  :math:`\mathrm{LSE}_m(s+b)=\mathrm{LSE}_m(s)+b`;
* :math:`\log k_j(\Delta_m)=-\Delta_m/\theta_j` on V and :math:`-\infty` on padding,
  :math:`\pi_j=` softmax over V, :math:`\kappa_j=\mathrm{LSE}_V(-\Delta/\theta_j)`,
  :math:`\theta_j=e^{\vartheta_j}`, :math:`\theta^{(0)}=(1,10,100)\,\bar g`;
* :math:`\phi_j=\mathrm{LSE}_V(s+\log\pi_j)`. Limits for fixed logits and non-empty V:
  :math:`\theta_j\to\infty` gives :math:`\mathrm{LME}_V(s)`; :math:`\theta_j\to0` gives
  :math:`\mathrm{LME}_{T}(s)` with :math:`T=\arg\min_{m\in V}\Delta_m` (all tied nearest events), where
  :math:`\mathrm{LME}_S(s)=\log(|S|^{-1}\sum_{m\in S}e^{s_m})`;
* identity :math:`e^{\phi_j+\kappa^{raw}_j}=\sum_V e^{-\Delta_m/\theta_j}e^{s_m}` with the raw mass
  :math:`\kappa^{raw}_j=\mathrm{LSE}_V(-\Delta/\theta_j)`, for non-empty V; it holds for the clipped
  :math:`\kappa_j` only when the clip does not bind (clipping raises the product: an upper bound);
  a Hawkes-kernel-inspired form, not a fitted Hawkes point process;
* clipping :math:`\kappa_j\leftarrow\max(\kappa_j,-20)` binds iff
  :math:`\sum_V e^{-\Delta_m/\theta_j}<e^{-20}`; necessary :math:`\min_{m\in V}\Delta_m>20\theta_j`,
  sufficient :math:`\min_{m\in V}\Delta_m>\theta_j(20+\log|V|)`;
* empty V: :math:`\phi:=0`, :math:`\kappa:=-20`, indicator :math:`=1`;
* zero-initialised adapter: same outputs as CRAFT-R at step 0 given identical backbone weights and
  execution conditions; :math:`\partial L/\partial\vartheta=0` while :math:`A=0`;
  :math:`A\neq0` permits but does not guarantee a non-zero gradient; :math:`192\cdot16+3=3{,}075`.

Canvas 720 px wide = 7.16 in (IEEE double column), so 1 px = 0.716 pt: body text 13 px ~ 9.3 pt,
smallest text 12 px ~ 8.6 pt, panel titles 14 px ~ 10 pt (IEEE Author Center: about 9-10 pt).

Output: ``figures/architecture_src/fig2_hkpr_mechanism.drawio``; exports go to ``figures/main/``.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "fig1", Path(__file__).resolve().parent / "phase8_fig1_drawio.py"
)
f1 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(f1)

box, text, edge, vertex, circle, curve, hook = (
    f1.box,
    f1.text,
    f1.edge,
    f1.vertex,
    f1.circle,
    f1.curve,
    f1.hook,
)
B_FILL, B_STROKE, B_DARK = f1.B_FILL, f1.B_STROKE, f1.B_DARK
H_FILL, H_STROKE, H_DARK = f1.H_FILL, f1.H_STROKE, f1.H_DARK
GREY = f1.GREY
NOTE = "#555555"

W = 720
PW = 354
COLS = (4, 362)
ROWS = ((4, 176), (186, 232), (424, 206))  # (y, height) per row
H = ROWS[-1][0] + ROWS[-1][1] + 4
BODY, SMALL, TITLE = 13, 12, 14


def panel(x, y, w, h, title, stroke, tcolor):
    vertex(
        x,
        y,
        w,
        h,
        "",
        f"rounded=1;arcSize=2;html=1;fillColor=none;strokeColor={stroke};dashed=1;"
        "dashPattern=6 3;strokeWidth=1.3;",
    )
    text(x + 6, y + 3, w - 12, 18, title, size=TITLE, bold=True, align="left", color=tcolor)


def rect(x, y, w, h, fill, stroke="none", extra=""):
    vertex(
        x,
        y,
        w,
        h,
        "",
        f"rounded=0;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=0.8;{extra}",
    )


def bars(x0, base, heights, fill, bw=10, gap=4):
    for i, hgt in enumerate(heights):
        rect(x0 + i * (bw + gap), base - hgt, bw, hgt, fill, B_DARK)


def lines(x, y, w, h, rows, size=BODY, align="left", color=f1.TXT, italic=False):
    text(x, y, w, h, "<br>".join(rows), size=size, align=align, color=color, italic=italic)


def panel_a(ox, oy, ph):
    panel(ox, oy, PW, ph, "(a) Standard: softmax discards the logit level", B_STROKE, B_DARK)
    base = oy + 98
    logits = [24, 40, 14, 32, 18]
    bars(ox + 16, base, logits, "#9FB8DA")
    bars(ox + 104, base, [v + 22 for v in logits], "#9FB8DA")
    edge(
        [(ox + 100, base - 22), (ox + 176, base - 22)],
        color=H_STROKE,
        dashed=1,
        width=1.0,
        arrow="none",
    )
    text(ox + 178, base - 31, 24, 16, "\\(b_c\\)", size=BODY, color=H_DARK, align="left")
    ex = [math.exp(v / 12) for v in logits]
    tot = sum(ex)
    bars(ox + 266, base, [round(58 * e / tot, 1) for e in ex], "#C9D7EA")
    edge([(ox + 204, base - 40), (ox + 258, base - 40)], color=GREY, width=1.2)
    text(ox + 196, base - 66, 70, 18, "\\(\\mathrm{softmax}_m\\)", size=SMALL)
    text(ox + 6, base + 3, 84, 18, "\\(s_m(c)\\)", size=BODY)
    text(ox + 92, base + 3, 96, 18, "\\(s_m(c)+b_c\\)", size=BODY)
    text(ox + 252, base + 3, 96, 18, "\\(a_m\\) (same)", size=BODY)
    lines(
        ox + 12,
        oy + 122,
        PW - 20,
        52,
        [
            "\\(\\mathrm{softmax}_m(s+b_c)=\\mathrm{softmax}_m(s)\\)",
            "\\(\\mathrm{LSE}_m(s+b_c)=\\mathrm{LSE}_m(s)+b_c\\)",
        ],
    )


def panel_b(ox, oy, ph):
    panel(ox, oy, PW, ph, "(b) Logits recomputed from hooks", H_STROKE, H_DARK)
    box(ox + 12, oy + 30, 70, 24, "\\(W_Q,b_Q\\)", "#FFFFFF", B_STROKE, size=BODY)
    box(ox + 12, oy + 64, 70, 24, "\\(W_K,b_K\\)", "#FFFFFF", B_STROKE, size=BODY)
    hook(ox + 92, oy + 42)
    hook(ox + 92, oy + 76)
    edge([(ox + 82, oy + 42), (ox + 166, oy + 42)], color=B_STROKE)
    edge([(ox + 82, oy + 76), (ox + 166, oy + 76)], color=B_STROKE)
    text(ox + 112, oy + 25, 34, 16, "\\(\\tilde q_c\\)", size=BODY, color=B_DARK)
    text(ox + 112, oy + 59, 34, 16, "\\(\\tilde k_m\\)", size=BODY, color=B_DARK)
    box(
        ox + 168,
        oy + 28,
        176,
        62,
        "CRAFT-R (unchanged):<br>\\(+M\\), \\(\\mathrm{softmax}_m\\), \\(\\sum_m a_m\\tilde v_m\\)",
        B_FILL,
        B_STROKE,
        size=SMALL,
    )
    edge(
        [(ox + 92, oy + 46), (ox + 92, oy + 113), (ox + 104, oy + 113)],
        color=H_STROKE,
        dashed=1,
        width=1.5,
    )
    box(
        ox + 106,
        oy + 98,
        238,
        30,
        "\\(s^{(\\ell,h)}_m(c)=\\tilde q^{(\\ell,h)}_c\\cdot\\tilde k^{(\\ell,h)}_m/\\sqrt{d_h}\\)",
        H_FILL,
        H_STROKE,
        size=BODY,
    )
    lines(
        ox + 12,
        oy + 134,
        PW - 20,
        38,
        [
            "\\(\\ell,h\\in\\{1,2\\}\\); mask \\(M\\) not added",
            "gradients reach \\(W_Q, W_K\\) (not detached)",
        ],
        size=SMALL,
    )


def panel_c(ox, oy, ph):
    panel(ox, oy, PW, ph, "(c) Masked multi-scale kernels", H_STROKE, H_DARK)
    x0, y0, pw, phh = ox + 30, oy + 36, 186, 66
    edge([(x0, y0 + phh), (x0 + pw + 8, y0 + phh)], color="#7A7A7A", width=1, arrow="block")
    edge([(x0, y0 + phh), (x0, y0 - 6)], color="#7A7A7A", width=1, arrow="block")
    rect(x0 + 4, y0 + 2, 40, phh - 2, "#EDEDED", "#B0B0B0", "fillStyle=hatch;dashed=1;")
    text(x0 + 2, y0 + 12, 44, 40, "pad<br>\\(\\pi{=}0\\)", size=SMALL, color=NOTE)
    ages = [9.0, 7.5, 6.0, 4.6, 3.3, 2.2, 1.2, 0.4]
    xs = [x0 + 56 + i * 18 for i in range(len(ages))]
    for col, th in ((H_DARK, 0.9), (H_STROKE, 3.0), ("#F2B27A", 30.0)):
        w = [math.exp(-a / th) for a in ages]
        z = sum(w)
        pts = [(round(x, 1), round(y0 + phh - 58 * wi / z / 0.6, 1)) for x, wi in zip(xs, w)]
        curve([(x, max(y, y0)) for x, y in pts], col, width=1.6)
    text(x0 + pw - 44, y0 + phh + 3, 62, 14, "newer \\(\\to\\)", size=SMALL, color=NOTE)
    text(x0 + 6, y0 - 16, 40, 14, "\\(\\pi_{j,m}\\)", size=SMALL, align="left")
    lines(
        ox + 236,
        oy + 40,
        112,
        60,
        [
            "<font color='#A65A12'>&#9644;</font> small \\(\\theta_1\\)",
            "<font color='#D9822B'>&#9644;</font> \\(\\theta_2\\)",
            "<font color='#F2B27A'>&#9644;</font> large \\(\\theta_3\\)",
        ],
        size=SMALL,
    )
    lines(
        ox + 12,
        oy + 122,
        PW - 20,
        88,
        [
            "\\(\\log k_j(\\Delta_m)=-\\Delta_m/\\theta_j\\) on \\(\\mathcal{V}\\); \\(-\\infty\\) if padded",
            "\\(\\pi_{j,m}=k_j(\\Delta_m)/\\sum_{m'\\in\\mathcal{V}}k_j(\\Delta_{m'})\\)",
            "\\(\\kappa^{\\mathrm{raw}}_j=\\log\\sum_{m\\in\\mathcal{V}}k_j(\\Delta_m)\\) (raw mass)",
            "\\(\\theta_j=e^{\\vartheta_j}\\), \\(\\theta^{(0)}=(1,10,100)\\,\\bar g\\)",
        ],
    )


def panel_d(ox, oy, ph):
    panel(ox, oy, PW, ph, "(d) Kernel-weighted log-partition", H_STROKE, H_DARK)
    box(
        ox + 10,
        oy + 28,
        PW - 20,
        48,
        "\\(\\phi_j(c)=\\mathrm{LSE}_{m\\in\\mathcal{V}}\\big(s_m(c)+\\log\\pi_{j,m}\\big)\\)<br>"
        "\\(=\\log\\sum_{m\\in\\mathcal{V}}\\pi_{j,m}\\,e^{s_m(c)}\\)",
        H_FILL,
        H_STROKE,
        size=BODY,
    )
    lines(
        ox + 12,
        oy + 80,
        PW - 20,
        76,
        [
            "fixed logits \\(s\\), \\(\\mathcal{V}\\neq\\emptyset\\): "
            "\\(\\theta_j\\to\\infty\\Rightarrow\\phi_j\\to\\mathrm{LME}_{\\mathcal{V}}(s)\\)",
            "\\(\\theta_j\\to0\\Rightarrow\\phi_j\\to\\mathrm{LME}_{\\mathcal{T}}(s)\\), "
            "\\(\\mathcal{T}=\\arg\\min_{m\\in\\mathcal{V}}\\Delta_m\\)",
            "\\(\\mathrm{LME}_S(s)=\\log\\big(|S|^{-1}\\sum_{m\\in S}e^{s_m}\\big)\\)",
        ],
    )
    box(
        ox + 10,
        oy + 160,
        PW - 20,
        66,
        "if \\(\\mathcal{V}\\neq\\emptyset\\) (raw mass; \\(=\\kappa_j\\) when unclipped):<br>"
        "\\(e^{\\phi_j(c)+\\kappa^{\\mathrm{raw}}_j}=\\sum_{m\\in\\mathcal{V}}e^{-\\Delta_m/\\theta_j}\\,e^{s_m(c)}\\)<br>"
        "Hawkes-kernel-inspired; not a fitted Hawkes process",
        "#FFFFFF",
        H_STROKE,
        size=SMALL,
        dashed=1,
    )


def panel_e(ox, oy, ph):
    panel(ox, oy, PW, ph, "(e) Features, clipping, empty history", H_STROKE, H_DARK)
    fx, fy, cw = ox + 34, oy + 48, 17
    for i in range(16):
        col = H_STROKE if i < 12 else ("#F2B27A" if i < 15 else "#FFFFFF")
        rect(fx + i * cw, fy, cw, 18, col, H_DARK)
    text(fx - 26, fy + 1, 24, 16, "\\(f_c\\)", size=BODY)
    text(fx, fy - 20, 12 * cw, 18, "\\(\\phi\\): 12 (per candidate)", size=SMALL)
    text(fx + 12 * cw - 8, fy + 20, 3 * cw + 16, 16, "\\(\\kappa_j\\): 3", size=SMALL)
    text(fx + 15 * cw - 6, fy - 20, 30, 18, "\\(\\mathbb{1}\\)", size=SMALL)
    lines(
        ox + 12,
        oy + 92,
        PW - 20,
        110,
        [
            "clipped: \\(\\kappa_j=\\max(\\kappa^{\\mathrm{raw}}_j,-20)\\)",
            "binds \\(\\Leftrightarrow\\sum_{m\\in\\mathcal{V}}e^{-\\Delta_m/\\theta_j}\\lt e^{-20}\\)",
            "necessary: \\(\\min_{m\\in\\mathcal{V}}\\Delta_m>20\\,\\theta_j\\)",
            "sufficient: \\(\\min_{m\\in\\mathcal{V}}\\Delta_m>\\theta_j(20+\\log|\\mathcal{V}|)\\)",
            "\\(\\mathcal{V}=\\emptyset\\): \\(\\phi:=0\\), \\(\\kappa_j:=-20\\), \\(\\mathbb{1}:=1\\)",
        ],
    )


def panel_f(ox, oy, ph):
    panel(ox, oy, PW, ph, "(f) Zero-initialised residual adapter", H_STROKE, H_DARK)
    for i, col in enumerate(("#9FB8DA", "#C9D7EA", "#DDE6F2")):
        rect(ox + 18, oy + 30 + i * 14, 14, 14, col, B_STROKE)
    text(ox + 4, oy + 74, 52, 16, "\\(x_c\\)", size=BODY)
    circle(ox + 86, oy + 51, 10, "\\(+\\)", "#FFFFFF", H_STROKE, size=14)
    edge([(ox + 32, oy + 51), (ox + 74, oy + 51)], color=B_STROKE)
    box(
        ox + 46,
        oy + 92,
        80,
        28,
        "\\(A\\in\\mathbb{R}^{192\\times16}\\)",
        "#FFFFFF",
        H_STROKE,
        size=SMALL,
        sw=1.6,
    )
    edge([(ox + 86, oy + 90), (ox + 86, oy + 63)], color=H_STROKE, width=1.5)
    edge([(ox + 28, oy + 106), (ox + 44, oy + 106)], color=H_STROKE)
    text(ox + 6, oy + 98, 22, 16, "\\(f_c\\)", size=BODY)
    box(ox + 118, oy + 38, 80, 26, "MLP \\(\\to z_c\\)", B_FILL, B_STROKE, size=BODY)
    edge([(ox + 96, oy + 51), (ox + 116, oy + 51)], color=B_STROKE)
    text(ox + 204, oy + 40, 146, 22, "\\(\\tilde x_c=x_c+Af_c\\)", size=BODY, align="left")
    lines(
        ox + 140,
        oy + 70,
        208,
        54,
        [
            "\\(A_0=0\\Rightarrow\\) same outputs as",
            "CRAFT-R, given identical backbone",
            "weights and execution",
        ],
        size=SMALL,
        italic=True,
        color=H_DARK,
    )
    lines(
        ox + 12,
        oy + 128,
        PW - 20,
        74,
        [
            "\\(\\partial L/\\partial\\vartheta=0\\) while \\(A=0\\); \\(A\\neq0\\) permits,",
            "but does not guarantee, \\(\\partial L/\\partial\\vartheta\\neq0\\)",
            "added: \\(192\\cdot16+3=3{,}075\\)",
        ],
    )


def build() -> None:
    (ya, ha), (yb, hb), (yc, hc) = ROWS
    panel_a(COLS[0], ya, ha)
    panel_b(COLS[1], ya, ha)
    panel_c(COLS[0], yb, hb)
    panel_d(COLS[1], yb, hb)
    panel_e(COLS[0], yc, hc)
    panel_f(COLS[1], yc, hc)


def main() -> int:
    f1.cells.clear()
    build()
    xml = (
        '<mxfile host="drawio" type="device">'
        '<diagram id="fig2" name="Figure 2 - HKPR mechanism">'
        f'<mxGraphModel dx="{W}" dy="{H}" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
        f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="1" shadow="0">'
        '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        + "".join(f1.cells)
        + "</root></mxGraphModel>"
        "</diagram></mxfile>"
    )
    f1.OUT.mkdir(parents=True, exist_ok=True)
    p = f1.OUT / "fig2_hkpr_mechanism.drawio"
    p.write_text(xml, encoding="utf-8")
    print(f"wrote {p} ({len(f1.cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
