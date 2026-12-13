"""fl_ids_style.py -- Publication-quality figure style for the FL-IDS project.

Import:
    from fl_ids_style import (apply_style, class_colors, save_fig, panel_labels,
                              annotate_bars, compact_num, PALETTE, PALETTE_EXT,
                              SEQ_CMAP, DIV_CMAP, COL1_W, COL2_W, TRAIN_C, VAL_C)

TARGET FORMAT -- IEEE Access two-column layout
    full-width figure  = 7.16 in  (COL2_W)
    single-column      = 3.50 in  (COL1_W)
Figures are authored at final print size, so 9 pt text really is 9 pt on the
printed page. Authoring at figsize=(16, 5) and letting the typesetter shrink it
by 2.2x is what made the previous legends illegible.

COLOUR SYSTEM
    categorical : Okabe-Ito colourblind-safe 8-hue set, extended with Paul Tol
                  hues to 12 for the 11-class N-BaIoT problem.
    sequential  : 'rocket_r'  -- perceptually uniform, dark = high
    diverging   : 'vlag'      -- centred at 0, for correlation matrices

class_colors() gives a STABLE name -> colour map, so a given attack class is the
same colour in every figure of the paper. For N-BaIoT the mapping is semantic:
benign is set apart, the five gafgyt_* variants form a light-to-dark blue ramp
and the five mirai_* variants a light-to-dark orange ramp, so the two botnet
families are legible at a glance instead of being 11 arbitrary tab20 hues.

OUTPUT
    save_fig() writes .png (600 dpi), .pdf and .svg. pdf.fonttype/ps.fonttype 42
    embeds TrueType rather than Type-3 fonts -- IEEE rejects Type-3.
"""
import os
import colorsys

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from cycler import cycler

# ── Palettes ─────────────────────────────────────────────────────────
# Okabe-Ito: the accessibility standard for scientific figures.
PALETTE = [
    "#0072B2",  # deep blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#666666",  # neutral grey
]
# Paul Tol hues that stay distinguishable alongside Okabe-Ito, for >8 categories.
PALETTE_EXT = PALETTE + ["#332288", "#44AA99", "#999933", "#882255"]

# Train/validation are the most-repeated pair in the project.
TRAIN_C = "#0072B2"   # was 'steelblue'
VAL_C   = "#D55E00"   # was 'tomato'
ACCENT_C = "#CC79A7"  # third series (e.g. privacy budget)
REF_C    = "#666666"  # reference lines, thresholds

# Seaborn registers 'rocket'/'mako'/'vlag' on import. Fall back gracefully so
# the offline replot scripts work without seaborn installed.
try:
    import seaborn as _sns  # noqa: F401
    SEQ_CMAP = "rocket_r"
    DIV_CMAP = "vlag"
except Exception:                                    # pragma: no cover
    SEQ_CMAP = "magma_r"
    DIV_CMAP = "RdBu_r"

# ── Canvas widths (inches) ───────────────────────────────────────────
COL1_W = 3.50    # IEEE Access single column
COL2_W = 7.16    # IEEE Access double column / full text width

SAVE_DPI = 600

# Vertical space one categorical row needs before its tick label collides with
# its neighbour, at the 8 pt tick size set in apply_style().
ROW_H = 0.19     # inches per category
BASE_H = 1.25    # axes decoration: title, x-label, tick labels


def h_for_rows(n_rows, base=BASE_H, row_h=ROW_H, minimum=2.1):
    """Figure height for a horizontal bar chart with n_rows categories.

    Fixed heights are the single biggest source of overlapping text: an 11-class
    N-BaIoT bar chart crammed into the same 3 in as a 5-class BoT-IoT one puts
    the tick labels on top of each other. Always size the canvas to the data.
    """
    return max(minimum, base + row_h * n_rows)


def new_fig(nrows=1, ncols=1, width=COL2_W, height=None, **kw):
    """plt.subplots() with constrained layout.

    Constrained layout, unlike tight_layout, reserves space for suptitles and
    for legends placed outside the axes -- which is what stops long legends
    from landing on top of the x-axis label.
    """
    if height is None:
        height = 2.6 * nrows
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)


def apply_style():
    """Install the project rcParams. Call once per notebook, after imports."""
    mpl.rcParams.update({
        # -- output -------------------------------------------------------
        "figure.dpi":        110,       # on-screen only
        "savefig.dpi":       SAVE_DPI,
        "savefig.bbox":      "tight",
        "savefig.facecolor": "white",
        "figure.facecolor":  "white",
        # Embed TrueType, not Type-3: IEEE rejects Type-3 fonts.
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
        "svg.fonttype":      "none",    # keeps text selectable/editable in SVG
        # -- typography ---------------------------------------------------
        "font.family":       "sans-serif",
        "font.sans-serif":   ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size":         9,
        "axes.titlesize":    10,
        "axes.titleweight":  "semibold",
        "axes.labelsize":    9,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   8,
        "legend.title_fontsize": 8,
        "figure.titlesize":  11,
        "figure.titleweight": "bold",
        "axes.unicode_minus": True,
        # -- axes ---------------------------------------------------------
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "axes.edgecolor":    "#4D4D4D",
        "axes.labelcolor":   "#1A1A1A",
        "text.color":        "#1A1A1A",
        "axes.prop_cycle":   cycler(color=PALETTE),
        "axes.axisbelow":    True,
        # -- grid ---------------------------------------------------------
        "axes.grid":         True,
        "axes.grid.axis":    "y",
        "grid.color":        "#D9D9D9",
        "grid.linewidth":    0.6,
        "grid.alpha":        0.8,
        # -- ticks --------------------------------------------------------
        "xtick.color":       "#4D4D4D",
        "ytick.color":       "#4D4D4D",
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        # -- legend -------------------------------------------------------
        "legend.frameon":       False,
        "legend.handlelength":  1.6,
        "legend.columnspacing": 1.2,
        "legend.labelspacing":  0.4,
        # -- lines --------------------------------------------------------
        "lines.linewidth":  1.4,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.0,
    })
    return mpl.rcParams


# ── Colour helpers ───────────────────────────────────────────────────
def _ramp(base, n, l_lo=0.66, l_hi=0.26):
    """n hex colours from light to dark, keeping the hue/saturation of `base`."""
    r, g, b = mcolors.to_rgb(base)
    h, _l, s = colorsys.rgb_to_hls(r, g, b)
    if n <= 1:
        return [mcolors.to_hex((r, g, b))]
    out = []
    for i in range(n):
        li = l_lo + (l_hi - l_lo) * i / (n - 1)
        out.append(mcolors.to_hex(colorsys.hls_to_rgb(h, li, min(1.0, s * 1.05))))
    return out


# BoT-IoT: DDoS/DoS are related volumetric attacks -> two blues of one family.
_BOT_MAP = {
    "ddos":           "#0072B2",   # deep blue
    "dos":            "#56B4E9",   # sky blue  (same family, lighter)
    "reconnaissance": "#E69F00",   # orange
    "recon":          "#E69F00",
    "theft":          "#D55E00",   # vermillion -- the rare, high-stakes class
    "normal":         "#009E73",   # bluish green -- benign
    "benign":         "#009E73",
}

_BENIGN_C = "#009E73"


def class_colors(class_names):
    """Stable class-name -> hex map, shared by every figure in the project.

    N-BaIoT gets a semantic assignment: benign stands apart, gafgyt_* form a
    light-to-dark blue ramp and mirai_* a light-to-dark orange ramp, so the two
    botnet families read as families rather than as 11 unrelated hues.
    Anything unrecognised falls back to PALETTE_EXT in order.

    Greyscale behaviour: the two ramps are offset by half a step so no class has
    an identical-luminance twin (min pairwise gap ~0.02, within-family ~0.09).
    Eleven categories cannot be fully separated by luminance alone -- that is
    beyond human discrimination -- so hue carries the family distinction and
    luminance carries the within-family ordering. In a pure greyscale print,
    adjacent cross-family pairs will read as similar; family membership stays
    legible because the ramps run in opposite phase.
    """
    names = list(class_names)
    lower = [str(n).strip().lower() for n in names]
    out = {}

    gafgyt = [n for n, lo in zip(names, lower) if lo.startswith("gafgyt")]
    mirai  = [n for n, lo in zip(names, lower) if lo.startswith("mirai")]

    if gafgyt or mirai:
        # N-BaIoT-style label set.
        for n, lo in zip(names, lower):
            if lo in ("benign", "normal"):
                out[n] = _BENIGN_C
        # The two ramps are offset by half a step in lightness so they
        # INTERLEAVE rather than align. Without the offset every gafgyt shade
        # has a near-identical luminance twin in the mirai ramp, and the two
        # families become indistinguishable in a greyscale print.
        for n, c in zip(sorted(gafgyt), _ramp("#0072B2", len(gafgyt),
                                              l_lo=0.68, l_hi=0.28)):
            out[n] = c
        for n, c in zip(sorted(mirai), _ramp("#D55E00", len(mirai),
                                             l_lo=0.61, l_hi=0.21)):
            out[n] = c

    spare = [c for c in PALETTE_EXT if c not in out.values()]
    k = 0
    for n, lo in zip(names, lower):
        if n in out:
            continue
        if lo in _BOT_MAP:
            out[n] = _BOT_MAP[lo]
        else:
            out[n] = spare[k % len(spare)] if spare else PALETTE_EXT[k % len(PALETTE_EXT)]
            k += 1
    return out


def class_color_list(class_names):
    """class_colors() flattened to a list in the given order (for ax.bar)."""
    cmap = class_colors(class_names)
    return [cmap[n] for n in class_names]


# ── Output ───────────────────────────────────────────────────────────
def save_fig(fig, name, outdir, formats=("png", "pdf", "svg"), close=False):
    """Write one figure as PNG (600 dpi) + PDF + SVG. Returns the paths."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in formats:
        p = os.path.join(outdir, "{}.{}".format(name, ext))
        if ext == "png":
            fig.savefig(p, format="png", dpi=SAVE_DPI,
                        bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(p, format=ext, bbox_inches="tight", facecolor="white")
        paths.append(p)
    if close:
        plt.close(fig)
    print("Saved: " + name + "." + "/".join(formats))
    return paths


# ── Annotation helpers ───────────────────────────────────────────────
def compact_num(x, decimals=1):
    """1_926_624 -> '1.9M';  135_000 -> '135k';  79 -> '79'."""
    x = float(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            v = x / div
            s = ("{:." + str(decimals) + "f}").format(v).rstrip("0").rstrip(".")
            return s + suf
    return "{:,.0f}".format(x)


def annotate_bars(ax, values, horizontal=True, fmt=compact_num,
                  pad_frac=0.012, fontsize=7.5, color="#1A1A1A"):
    """Value labels just outside each bar, with padding scaled to the axis span.

    Works on log axes too (pad becomes multiplicative).
    """
    vals = list(values)
    if not vals:
        return
    axis = ax.xaxis if horizontal else ax.yaxis
    is_log = (ax.get_xscale() if horizontal else ax.get_yscale()) == "log"
    lo, hi = (ax.get_xlim() if horizontal else ax.get_ylim())
    span = (hi - lo) if not is_log else None

    for i, v in enumerate(vals):
        label = fmt(v) if callable(fmt) else fmt.format(v)
        if is_log:
            pos = v * (1.0 + pad_frac * 12) if v > 0 else lo
        else:
            pos = v + span * pad_frac
        if horizontal:
            ax.text(pos, i, label, va="center", ha="left",
                    fontsize=fontsize, color=color)
        else:
            ax.text(i, pos, label, ha="center", va="bottom",
                    fontsize=fontsize, color=color)
    del axis


def panel_labels(axes, labels=None, **_ignored):
    """Prefix each axes title with (a), (b), (c) ... left-aligned.

    Written INTO the title rather than floated at (x=-0.09, y=1.08) in axes
    coordinates. A floating label overlaps a long y-axis label (e.g. 'Samples
    (log scale)') and sits at the same height as the axes title. Putting it in
    the title slot means the layout engine accounts for it and it cannot
    collide with anything.
    """
    try:
        flat = list(axes.ravel())
    except AttributeError:
        flat = list(axes) if isinstance(axes, (list, tuple)) else [axes]
    if labels is None:
        labels = ["({})".format(chr(ord("a") + i)) for i in range(len(flat))]
    for ax, lab in zip(flat, labels):
        # Matplotlib keeps three independent title artists per axes (left,
        # center, right). Writing the left one without clearing the center one
        # renders BOTH, so '(a) Samples per class' lands on top of
        # 'Samples per class'. Move the text across explicitly.
        if ax.get_title(loc="left").startswith(lab):
            continue
        existing = ax.get_title(loc="center")
        if existing:
            ax.set_title("", loc="center")
        ax.set_title("{} {}".format(lab, existing).rstrip(), loc="left")
    return flat


def legend_outside(ax, ncol=1, title=None, loc="upper left",
                   bbox=(1.01, 1.0), **kw):
    """Move a legend clear of the data -- used whenever there are >6 entries."""
    return ax.legend(loc=loc, bbox_to_anchor=bbox, ncol=ncol, title=title,
                     frameon=False, **kw)


def legend_below(fig, handles=None, labels=None, ncol=3, title=None, **kw):
    """Figure-level legend under everything, with space reserved for it.

    Use this instead of ax.legend(bbox_to_anchor=(0.5, -0.3)): an axes-level
    legend anchored outside the axes is invisible to the layout engine, so it
    lands on top of the x-axis label. 'outside lower center' is handled by
    constrained layout.
    """
    kw.setdefault("frameon", False)
    if handles is None:
        return fig.legend(loc="outside lower center", ncol=ncol, title=title, **kw)
    return fig.legend(handles, labels, loc="outside lower center",
                      ncol=ncol, title=title, **kw)


def stack_labels(ax, values, colors=None, horizontal=True, min_pct=9.0,
                 fontsize=7.5, fmt="{:.0f}%"):
    """Percentage labels inside a 100% stacked bar, skipping narrow segments.

    A segment needs roughly 9% of the bar to fit '17%' at 7.5 pt; below that the
    labels of adjacent segments run together ('8%7%12%13%'). Narrow segments are
    left unlabelled and read from the legend instead.
    """
    pos = 0.0
    for i, v in enumerate(values):
        if v >= min_pct:
            centre = pos + v / 2.0
            if horizontal:
                ax.text(centre, 0, fmt.format(v), ha="center", va="center",
                        fontsize=fontsize, color="white", fontweight="bold")
            else:
                ax.text(0, centre, fmt.format(v), ha="center", va="center",
                        fontsize=fontsize, color="white", fontweight="bold")
        pos += v
    return ax


def no_grid(*axes):
    """Turn the background grid off (heatmaps, pie charts, tables)."""
    for ax in axes:
        ax.grid(False)


print("fl_ids_style loaded -- Okabe-Ito palette, IEEE column widths, "
      "600 dpi PNG + PDF + SVG output.")

