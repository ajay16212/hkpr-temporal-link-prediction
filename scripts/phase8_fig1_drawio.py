r"""Generate Figure 1 (overall HKPR architecture) as an editable draw.io file.

Every component and dimension was checked against the frozen code and the official
checkpoints (audit of 2026-12-23):

* ``D:/R/CRAFT/models/CRAFT.py``: :math:`K=\mathrm{LN}(E[x_m]+P_m)\in\mathbb{R}^{L\times 64}`
  (shared by both layers), :math:`Q^{(0)}=\mathrm{LN}(E[c])`, additive mask
  :math:`M\in\{0,-10^4\}` for padded history, time feature
  :math:`t-t^{\mathrm{lu}}_c\to\mathrm{Linear}(1{\to}64)\to\mathrm{LN}`, repeat count
  :math:`n_c=\sum_m\mathbb{1}[x_m=c]\to\mathrm{Linear}(1{\to}64)\to\mathrm{LN}`, output MLP
  :math:`192\to192\to1` with PReLU and no skip connection.
* ``modules.py`` ``MultiHeadCrossAttentionbyHand``: biased :math:`W_Q,W_K,W_V`
  (64x64), :math:`s=\tilde q\cdot\tilde k/\sqrt{32}+M`, softmax over :math:`m`,
  :math:`\mathrm{LN}(W_O\,\mathrm{ctx})+q`, then FFN :math:`64\to256\to64` (GELU),
  :math:`\mathrm{LN}(\cdot)+\mathrm{input}`; two layers, two heads.
* ``scripts/phase8_hkpr.py``: forward hooks capture the outputs of ``query`` and ``key``
  (:math:`\tilde Q_\ell,\tilde K_\ell`) and HKPR *recomputes*
  :math:`S=\tilde Q\tilde K^\top/\sqrt{d_h}` without CRAFT's mask; padded positions are
  excluded through :math:`\log\pi=-\infty`. Adapter :math:`A\in\mathbb{R}^{192\times16}`
  (3,072 weights, no bias, zero-initialised) plus 3 learnable :math:`\log\theta_j` gives the
  recorded 3,075 added parameters.

Output: ``figures/architecture_src/fig1_hkpr_architecture.drawio`` (editable source).
Exports: ``python scripts/phase8_export_drawio.py`` (draw.io CLI) into ``figures/main/``. Canvas width
960 px maps to 7.16 in (IEEE double column), 1 px = 0.537 pt. Closure revision (2026-12-23): body text,
labels and sub-panel labels are 16 px (about 8.6 pt at 7.16 in; 15 px = 8.1 pt for history and catalogue
node labels), the container title is 17 px (9.1 pt) and panel titles are 18 px bold (9.7 pt); MathJax
sub/superscripts render smaller. Secondary details (biases, 64x64 projection sizes, FFN 64-256-64 with
GELU, Linear(1->64) feature encoders, MLP 192-192-1 with PReLU, L = 30, padding mask values,
definitions of t^lu_c and n_c, the no-bias adapter and the A_0 = 0 equivalence condition) moved to the
caption. Dropout is omitted.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = (
    Path(__file__).resolve().parents[1] / "results" / "phase8_hkpr" / "figures" / "architecture_src"
)
W, H = 960, 548

# palette: backbone = slate blue, HKPR = orange, inputs = neutral grey
B_FILL, B_STROKE, B_DARK = "#EAF0F8", "#5B7BA6", "#34507A"
H_FILL, H_STROKE, H_DARK = "#FDEEDC", "#D9822B", "#A65A12"
N_FILL, N_STROKE = "#F5F5F5", "#8C8C8C"
TXT = "#1F1F1F"
GREY = "#4D4D4D"
FONT = "fontFamily=Helvetica;fontColor=#1F1F1F;"

cells: list[str] = []
# font-size remap applied by the helpers; identity by default (Fig. 2 imports these helpers),
# enlarged in build() for Fig. 1 so annotations print larger at 7.16 in
FONT_MAP: dict[int, int] = {}


def fsz(size: int) -> int:
    return FONT_MAP.get(size, size)


_n = [1]


def nid() -> str:
    _n[0] += 1
    return f"c{_n[0]}"


def vertex(x, y, w, h, label="", style="", cid=None) -> str:
    cid = cid or nid()
    cells.append(
        f'<mxCell id="{cid}" value={quoteattr(label)} style={quoteattr(style)} vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )
    return cid


def text(x, y, w, h, label, size=12, bold=False, align="center", color=TXT, italic=False):
    fs = (1 if bold else 0) + (2 if italic else 0)
    return vertex(
        x,
        y,
        w,
        h,
        label,
        f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;fontSize={fsz(size)};"
        f"fontStyle={fs};fontFamily=Helvetica;fontColor={color};spacing=0;",
    )


def box(x, y, w, h, label, fill, stroke, size=12, rounded=1, dashed=0, bold=False, sw=1.2):
    return vertex(
        x,
        y,
        w,
        h,
        label,
        f"rounded={rounded};arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
        f"strokeWidth={sw};dashed={dashed};fontSize={fsz(size)};fontStyle={1 if bold else 0};{FONT}spacing=2;",
    )


def panel(x, y, w, h, title, stroke, fill="none", tcolor=TXT, tx=0, size=13):
    vertex(
        x,
        y,
        w,
        h,
        "",
        f"rounded=1;arcSize=2;html=1;fillColor={fill};strokeColor={stroke};dashed=1;dashPattern=6 3;strokeWidth=1.3;",
    )
    text(
        x + 6 + tx, y + 2, w - 12 - tx, 22, title, size=size, bold=True, align="left", color=tcolor
    )


def circle(cx, cy, r, label, fill, stroke, size=12, sw=1.2):
    return vertex(
        cx - r,
        cy - r,
        2 * r,
        2 * r,
        label,
        f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fill};strokeColor={stroke};"
        f"strokeWidth={sw};fontSize={fsz(size)};{FONT}spacing=0;",
    )


def edge(pts, label="", color=GREY, dashed=0, width=1.3, arrow="block", size=11, lpos=None):
    """Polyline edge through absolute points; the last point carries the arrowhead."""
    cid = nid()
    (sx, sy), (tx, ty) = pts[0], pts[-1]
    mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
    arr = f'<Array as="points">{mids}</Array>' if mids else ""
    st = (
        f"edgeStyle=none;html=1;rounded=0;endArrow={arrow};endFill=1;endSize=5;strokeColor={color};"
        f"strokeWidth={width};dashed={dashed};fontSize={fsz(size)};{FONT}labelBackgroundColor=#FFFFFF;"
    )
    cells.append(
        f'<mxCell id="{cid}" value={quoteattr(label)} style={quoteattr(st)} edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx}" y="{sy}" as="sourcePoint"/>'
        f'<mxPoint x="{tx}" y="{ty}" as="targetPoint"/>{arr}'
        + (f'<mxPoint x="{lpos[0]}" y="{lpos[1]}" as="offset"/>' if lpos else "")
        + "</mxGeometry></mxCell>"
    )
    return cid


def matrix(x, y, rows, cols, cw, ch, fills, stroke):
    """A grid of small cells (embedding matrix / logit heat map); fills[r][c] or one colour."""
    for r in range(rows):
        for c in range(cols):
            f = fills[r][c] if isinstance(fills, list) else fills
            vertex(
                x + c * cw,
                y + r * ch,
                cw,
                ch,
                "",
                f"rounded=0;html=1;fillColor={f};strokeColor={stroke};strokeWidth=0.6;",
            )


def curve(pts, color, width=1.6):
    cid = nid()
    (sx, sy), (tx, ty) = pts[0], pts[-1]
    mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
    st = f"curved=1;html=1;endArrow=none;strokeColor={color};strokeWidth={width};"
    cells.append(
        f'<mxCell id="{cid}" value="" style={quoteattr(st)} edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx}" y="{sy}" as="sourcePoint"/>'
        f'<mxPoint x="{tx}" y="{ty}" as="targetPoint"/><Array as="points">{mids}</Array>'
        "</mxGeometry></mxCell>"
    )


def hook(cx, cy):
    """Forward-hook marker: an orange dot on a backbone wire."""
    circle(cx, cy, 4, "", H_STROKE, H_DARK, sw=1)


SHADES = ["#F7E3CF", "#EFC39A", "#E3A066", "#D9822B", "#F2D2B1", "#E8B07E"]


def heatmap(x, y, seed):
    fills = [[SHADES[(seed * r + 5 * c + seed) % 6] for c in range(7)] for r in range(6)]
    matrix(x, y, 6, 7, 9, 8, fills, "#FFFFFF")


def build() -> None:
    """Lay out Figure 1. Sizes are in canvas px (960 px = 7.16 in, 1 px = 0.537 pt)."""
    FONT_MAP.clear()
    S, T = 16, 18  # body text ~8.6 pt; panel titles ~9.7 pt (bold)
    # ============================================================ (a) temporal graph + history
    panel(6, 6, 166, 288, "(a) Input graph", N_STROKE, size=T)
    u = (34, 90)
    dsts = {"\\(a\\)": (142, 44), "\\(b\\)": (142, 90), "\\(d\\)": (142, 136)}
    tl = {"\\(a\\)": "\\(t_1,t_4\\)", "\\(b\\)": "\\(t_2\\)", "\\(d\\)": "\\(t_3\\)"}
    for k, (x, y) in dsts.items():
        edge([(u[0] + 14, u[1]), (x - 13, y)], tl[k], color="#7A7A7A", arrow="none", size=S)
    for k, (x, y) in dsts.items():
        circle(x, y, 13, k, "#FFFFFF", N_STROKE, size=S)
    edge([(u[0] + 12, u[1] + 9), (130, 176)], "", color=H_STROKE, dashed=1, arrow="none")
    text(62, 140, 24, 20, "\\(t\\)", size=S, color=H_DARK)
    circle(142, 182, 13, "?", "#FFFFFF", H_STROKE, size=S)
    circle(*u, 15, "\\(u\\)", "#DDE6F2", B_STROKE, size=S)
    text(8, 198, 162, 20, "query \\((u,?,t)\\)", size=S)
    # causal history timeline (strictly before t)
    edge([(14, 254), (166, 254)], color=GREY, width=1.1, arrow="block")
    for xv, nm in zip(
        [26, 54, 82, 124], ["\\(x_1\\)", "\\(x_2\\)", "\\(x_3\\)", "\\(x_L\\)"], strict=True
    ):
        circle(xv, 238, 11, nm, "#FFFFFF", N_STROKE, size=15)
        vertex(xv - 0.6, 249, 1.2, 11, "", "rounded=0;html=1;fillColor=#4D4D4D;strokeColor=none;")
    text(96, 228, 16, 20, "…", size=S)
    text(14, 258, 26, 18, "\\(\\tau_1\\)", size=15)
    text(111, 258, 26, 18, "\\(\\tau_L\\)", size=15)
    vertex(155.2, 244, 1.6, 20, "", f"rounded=0;html=1;fillColor={H_STROKE};strokeColor=none;")
    text(148, 258, 16, 18, "\\(t\\)", size=15, color=H_DARK)
    edge([(125, 282), (155, 282)], color=H_STROKE, width=1.1, arrow="block")
    edge([(155, 282), (125, 282)], color=H_STROKE, width=1.1, arrow="block")
    text(48, 273, 58, 20, "\\(\\Delta_m\\)", size=S, color=H_DARK, align="right")

    # ============================================================ (b) CRAFT-R backbone
    panel(
        180,
        6,
        774,
        288,
        "(b) CRAFT-R backbone (existing; trained jointly with HKPR)",
        B_STROKE,
        tcolor=B_DARK,
        size=T,
    )
    # left column: K (history keys), Q0 (candidate queries), catalogue
    matrix(200, 40, 5, 6, 9, 7, "#C9D7EA", "#FFFFFF")
    text(184, 78, 86, 20, "history \\(K\\)", size=S)
    matrix(200, 118, 5, 6, 9, 7, "#9FB8DA", "#FFFFFF")
    text(184, 156, 86, 40, "candidates<br>\\(Q^{(0)}\\)", size=S)
    for i, xv in enumerate([204, 256]):
        circle(xv, 228, 11, ["\\(c_1\\)", "\\(c_C\\)"][i], "#FFFFFF", N_STROKE, size=15)
    text(222, 218, 16, 20, "…", size=S)
    text(182, 244, 92, 20, "catalogue \\(\\mathcal{C}\\)", size=S)
    edge([(230, 216), (230, 198)], color=GREY)
    # history -> K (the wire leaves the timeline and climbs the gap between panels)
    edge([(135, 238), (176, 238), (176, 57), (198, 57)], color="#7A7A7A")

    # cross-attention layer container
    vertex(
        268,
        36,
        590,
        178,
        "",
        f"rounded=1;arcSize=4;html=1;fillColor={B_FILL};strokeColor={B_STROKE};strokeWidth=1.2;",
    )
    text(
        276,
        38,
        330,
        22,
        "cross-attention layer \\(\\ell=1,2\\)",
        size=17,
        bold=True,
        align="left",
        color=B_DARK,
    )
    box(810, 40, 40, 20, "\\(\\times 2\\)", "#FFFFFF", B_STROKE, size=S)
    # projections W_V, W_K, W_Q (biased, 64x64: caption)
    box(284, 60, 58, 26, "\\(W_V\\)", "#FFFFFF", B_STROKE, size=S)
    box(284, 100, 58, 26, "\\(W_K\\)", "#FFFFFF", B_STROKE, size=S)
    box(284, 150, 58, 26, "\\(W_Q\\)", "#FFFFFF", B_STROKE, size=S)
    edge([(254, 57), (276, 57), (276, 73), (282, 73)], color=B_STROKE)
    edge([(276, 57), (276, 113), (282, 113)], color=B_STROKE)
    edge([(254, 135), (270, 135), (270, 163), (282, 163)], color=B_STROKE)
    text(280, 180, 66, 22, "\\(q^{(\\ell-1)}_c\\)", size=S, color=B_DARK)
    # projected keys / queries into the scaled dot product
    edge([(342, 113), (362, 113), (362, 130), (376, 130)], color=B_STROKE)
    edge([(342, 163), (376, 163)], color=B_STROKE)
    hook(352, 113)
    hook(352, 163)
    text(358, 94, 92, 22, "\\(\\tilde Q\\tilde K^{\\top}\\!/\\sqrt{d_h}\\)", size=S)
    heatmap(384, 118, 2)
    heatmap(378, 124, 3)
    text(374, 178, 76, 22, "\\(S^{(\\ell,h)}\\)", size=S)
    # additive padding mask M
    circle(470, 146, 10, "\\(+\\)", "#FFFFFF", B_STROKE, size=S)
    edge([(442, 146), (458, 146)], color=B_STROKE)
    text(458, 104, 24, 20, "\\(M\\)", size=S)
    edge([(470, 124), (470, 134)], color=B_STROKE)
    box(488, 132, 70, 28, "softmax", "#FFFFFF", B_STROKE, size=S)
    edge([(480, 146), (486, 146)], color=B_STROKE)
    box(568, 132, 54, 28, "\\(a^{\\top}\\tilde V\\)", "#FFFFFF", B_STROKE, size=S)
    edge([(558, 146), (566, 146)], color=B_STROKE)
    edge([(342, 73), (595, 73), (595, 130)], color=B_STROKE)
    text(598, 82, 26, 20, "\\(\\tilde V\\)", size=S, color=B_DARK)
    # output projection + LN, then the residual add of the query (code order: LN before +)
    box(632, 132, 68, 28, "\\(W_O\\), LN", "#FFFFFF", B_STROKE, size=S)
    edge([(622, 146), (630, 146)], color=B_STROKE)
    circle(718, 146, 10, "\\(+\\)", "#FFFFFF", B_STROKE, size=S)
    edge([(700, 146), (706, 146)], color=B_STROKE)
    edge([(718, 98), (718, 134)], color=B_STROKE)
    text(688, 76, 60, 22, "\\(q^{(\\ell-1)}_c\\)", size=S, color=B_DARK)
    # feed-forward block (GELU, 64->256->64: caption), LN, own residual
    box(738, 132, 78, 28, "FFN, LN", "#FFFFFF", B_STROKE, size=S)
    edge([(728, 146), (736, 146)], color=B_STROKE)
    circle(834, 146, 10, "\\(+\\)", "#FFFFFF", B_STROKE, size=S)
    edge([(818, 146), (822, 146)], color=B_STROKE)
    edge([(731, 146), (731, 114), (834, 114), (834, 134)], color=B_STROKE, width=1.1)
    text(782, 178, 70, 22, "\\(\\to q^{(\\ell)}_c\\)", size=S, color=B_DARK)

    # candidate-side scalar features (definitions of t^lu_c and n_c: caption)
    box(
        600,
        222,
        248,
        26,
        "\\(t-t^{\\mathrm{lu}}_c\\ \\to\\) Linear, LN",
        "#FFFFFF",
        B_STROKE,
        size=S,
    )
    box(600, 254, 248, 26, "\\(n_c\\ \\to\\) Linear, LN", "#FFFFFF", B_STROKE, size=S)

    # concatenated scorer input x_c in R^192
    sx0 = 874
    for i, (col, lab) in enumerate(
        (("#9FB8DA", "\\(q^{(2)}_c\\)"), ("#C9D7EA", "time"), ("#DDE6F2", "repeat"))
    ):
        vertex(
            sx0,
            84 + i * 34,
            20,
            34,
            "",
            f"rounded=0;html=1;fillColor={col};strokeColor={B_STROKE};strokeWidth=0.8;",
        )
        text(sx0 + 24, 84 + i * 34 + 7, 56, 20, lab, size=S, align="left")
    text(862, 58, 92, 22, "\\(x_c\\in\\mathbb{R}^{192}\\)", size=S)
    edge([(844, 146), (862, 146), (862, 101), (872, 101)], color=B_STROKE)
    edge([(848, 235), (866, 235), (866, 135), (872, 135)], color=B_STROKE, width=1.2)
    edge([(848, 267), (870, 267), (870, 169), (872, 169)], color=B_STROKE, width=1.2)

    # ============================================================ (c) HKPR readout
    panel(6, 300, 756, 206, "(c) HKPR readout (proposed)", H_STROKE, tcolor=H_DARK, size=T, tx=366)
    # multi-scale exponential kernel bank
    box(14, 334, 190, 160, "", H_FILL, H_STROKE)
    text(18, 336, 182, 20, "multi-scale kernels", size=S, bold=True, color=H_DARK)
    edge([(140, 286), (140, 332)], "", color=H_STROKE, width=1.3)
    ox, oy, ww, hh = 30, 364, 78, 50
    edge([(ox, oy + hh), (ox + ww + 6, oy + hh)], color="#7A7A7A", width=1, arrow="block")
    edge([(ox, oy + hh), (ox, oy - 4)], color="#7A7A7A", width=1, arrow="block")
    for col, decay in ((H_DARK, 0.18), (H_STROKE, 0.45), ("#F2B27A", 0.85)):
        pts = []
        for i in range(9):
            xx = i / 8
            yy = 2.71828 ** (-xx / decay)
            pts.append((round(ox + xx * ww, 1), round(oy + hh - yy * hh, 1)))
        curve(pts, col)
    text(84, 416, 24, 20, "\\(\\Delta\\)", size=S)
    text(116, 362, 86, 44, "\\(e^{-\\Delta/\\theta_j}\\)<br>\\(j=1,2,3\\)", size=S, align="left")
    text(18, 446, 182, 22, "learned \\(\\theta_j\\)", size=S, color=H_DARK)
    # captured projections -> recomputed logits (no mask)
    edge([(352, 167), (352, 350)], "", color=H_STROKE, dashed=1, width=1.6)
    text(
        246,
        310,
        100,
        40,
        "captured<br>\\(\\tilde Q_\\ell,\\tilde K_\\ell\\)",
        size=S,
        italic=True,
        color=H_DARK,
        align="right",
    )
    box(
        264,
        352,
        182,
        72,
        "\\(s^{(\\ell,h)}_m(c)=\\)<br>\\(\\tilde q_c\\cdot\\tilde k_m/\\sqrt{d_h}\\)<br>no mask",
        H_FILL,
        H_STROKE,
        size=S,
    )
    # kernel-weighted log-partition readout
    box(
        460,
        352,
        182,
        72,
        "\\(\\phi^{(\\ell,h)}_j(c)=\\)<br>\\(\\mathrm{LSE}_m(s_m{+}\\log\\pi_{j,m})\\)<br>"
        "\\(2{\\times}2{\\times}3=12\\)",
        H_FILL,
        H_STROKE,
        size=S,
    )
    edge([(446, 388), (458, 388)], color=H_STROKE)
    # kernel outputs: log pi -> phi; kappa and empty-history indicator -> f_c
    edge([(204, 440), (551, 440), (551, 426)], color=H_STROKE)
    text(210, 419, 56, 20, "\\(\\log\\pi_j\\)", size=S, color=H_DARK, align="left")
    edge([(204, 462), (640, 462), (640, 421), (650, 421)], color=H_STROKE)
    text(210, 441, 120, 20, "\\(\\kappa_j\\) (3)", size=S, color=H_DARK, align="left")
    edge([(204, 484), (646, 484), (646, 433), (650, 433)], color=H_STROKE)
    text(
        210,
        463,
        200,
        20,
        "\\(\\mathbb{1}[\\mathcal{V}=\\emptyset]\\) (1)",
        size=S,
        color=H_DARK,
        align="left",
    )
    # feature vector f_c in R^16: 12 phi | 3 kappa | 1 indicator
    fx, yy = 652, 340
    for n, col in ((12, H_STROKE), (3, "#F2B27A"), (1, "#FFFFFF")):
        for _ in range(n):
            vertex(
                fx,
                yy,
                18,
                6,
                "",
                f"rounded=0;html=1;fillColor={col};strokeColor={H_DARK};strokeWidth=0.5;",
            )
            yy += 6
    text(636, 318, 84, 22, "\\(f_c\\in\\mathbb{R}^{16}\\)", size=S)
    edge([(642, 388), (650, 388)], color=H_STROKE)
    # zero-initialised adapter (no bias: caption)
    box(
        686,
        344,
        70,
        86,
        "adapter<br>\\(A\\)<br>\\(192{\\times}16\\)<br>\\(A_0=0\\)",
        "#FFFFFF",
        H_STROKE,
        size=S,
        sw=1.6,
    )
    edge([(670, 388), (684, 388)], color=H_STROKE)

    # ============================================================ (d) scoring and training
    panel(770, 300, 184, 206, "(d) Scoring", N_STROKE, size=T)
    circle(884, 388, 12, "\\(+\\)", "#FFFFFF", H_STROKE, size=S)
    edge([(884, 188), (884, 374)], color=B_STROKE)
    edge([(756, 388), (870, 388)], color=H_STROKE, width=1.6)
    text(776, 364, 60, 22, "\\(Af_c\\)", size=S, color=H_DARK)
    box(782, 414, 160, 30, "MLP \\(\\to z_c\\)", B_FILL, B_STROKE, size=S)
    edge([(884, 400), (884, 412)], color=B_STROKE)
    box(782, 456, 160, 40, "listwise CE over \\(\\mathcal{C}\\)", "#FFFFFF", N_STROKE, size=S)
    edge([(884, 444), (884, 454)], color=GREY)

    # ============================================================ legend
    y = 520
    box(10, y, 24, 16, "", B_FILL, B_STROKE, rounded=0)
    text(40, y - 2, 220, 20, "CRAFT-R backbone (existing)", size=S, align="left")
    box(266, y, 24, 16, "", H_FILL, H_STROKE, rounded=0)
    text(296, y - 2, 290, 20, "HKPR (proposed; +3,075 parameters)", size=S, align="left")
    circle(600, y + 8, 4, "", H_STROKE, H_DARK, sw=1)
    edge([(608, y + 8), (640, y + 8)], color=H_STROKE, dashed=1, width=1.6)
    text(646, y - 2, 300, 20, "forward hook on \\(W_Q\\), \\(W_K\\) outputs", size=S, align="left")


def main() -> int:
    build()
    xml = (
        '<mxfile host="drawio" type="device">'
        '<diagram id="fig1" name="Figure 1 - HKPR overall architecture">'
        f'<mxGraphModel dx="{W}" dy="{H}" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
        f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="1" shadow="0">'
        '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        + "".join(cells)
        + "</root></mxGraphModel>"
        "</diagram></mxfile>"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "fig1_hkpr_architecture.drawio"
    p.write_text(xml, encoding="utf-8")
    print(f"wrote {p} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
