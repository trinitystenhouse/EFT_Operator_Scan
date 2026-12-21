import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from cycler import cycler
import os


STYLE_ENV_VAR = "TRINITY_PLOT_STYLE"
STYLE_CHOICES = (
    "paper",
    "conference",
    "conference_dark",
    "conference_light",
    "dark_transparent",
    "light_transparent",
    "light",
    "dark",
    "talk",
)


_STYLE_ALIASES = {
    "publication": "paper",
    "pub": "paper",
    "journal": "paper",
    "conference": "conference_dark",
    "conf": "conference_dark",
    "conference_dark": "conference_dark",
    "conference-dark": "conference_dark",
    "dark_conference": "conference_dark",
    "dark-conference": "conference_dark",
    "dark_transparent": "conference_dark",
    "dark-transparent": "conference_dark",
    "transparent": "conference_dark",
    "conference_light": "conference_light",
    "conference-light": "conference_light",
    "light_conference": "conference_light",
    "light-conference": "conference_light",
    "light_transparent": "conference_light",
    "light-transparent": "conference_light",
    # 'talk' == conference_dark geometry (transparent, light ink) but in the
    # phd-talk-design sans face at lecture-theatre sizes. See TALK_* below.
    "talk": "talk",
    "seminar": "talk",
    "slides": "talk",
    "conference_talk": "talk",
    "conference-talk": "talk",
}

# --- talk-design tokens -----------------------------------------------------
# Ink is the deck's primary/secondary text so figures sit on #0B0A1A without
# looking like a pasted-in paper figure. Backgrounds stay transparent.
TALK_INK = "#F2EFF7"
TALK_INK_DIM = "#A9A2C0"
TALK_GRID = "#5A5478"
# Aptos first (present on machines with Office), then the usual humanist
# sans fallbacks. Carlito is the closest face available on bare Linux/CI, so
# sandbox renders stay visually near the real thing.
SANS_FONT_STACK = [
    "Aptos", "Aptos Display", "Helvetica Neue", "Helvetica", "Arial",
    "Carlito", "Liberation Sans", "DejaVu Sans",
]
TALK_FONT_STACK = SANS_FONT_STACK   # back-compat alias

# Styles that render in a sans face rather than the paper's Times chain.
# A projected figure is read at distance and usually sits on a slide whose
# body text is sans, so a serif figure reads as a pasted-in paper crop. The
# print styles keep the serif chain -- that is what the journal expects.
SANS_STYLES = frozenset({"conference_dark", "conference_light", "talk"})


# --------------------------------------------------------------------------- #
# PER-STYLE SIZING
# --------------------------------------------------------------------------- #
# Every style gets three numbers, so a script can move from print to projection
# without hand-editing figsizes:
#
#   scale      multiplier on figure width AND height (aspect preserved).
#              Feed print inches through scaled_figsize() to pick it up.
#   fontsize   base_fontsize used when the caller passes None.
#   linewidth  lines.linewidth used when the caller passes None.
#
# 'paper' is the print baseline. The conference/light/dark styles are read off
# a slide, so they get a bigger canvas, heavier ink and larger type together --
# and type grows FASTER than the canvas (15/10 = 1.5x vs scale 1.35x), because
# scaling a figure up without scaling type only restores print proportions and
# nothing actually becomes more legible.
#
# 'talk' is deliberately left at scale 1.0: it is already tuned for lecture-
# theatre projection at 17pt on a print-width canvas, and enlarging the canvas
# under it would make its type RELATIVELY smaller than it is today. Raise
# STYLE_SIZING["talk"]["scale"] if you want the bigger canvas there too.
STYLE_SIZING = {
    "paper":            {"scale": 1.00, "fontsize": 10, "linewidth": 1.5},
    "light":            {"scale": 1.35, "fontsize": 15, "linewidth": 2.4},
    "dark":             {"scale": 1.35, "fontsize": 15, "linewidth": 2.4},
    "conference_light": {"scale": 1.35, "fontsize": 15, "linewidth": 2.4},
    "conference_dark":  {"scale": 1.35, "fontsize": 15, "linewidth": 2.4},
    "talk":             {"scale": 1.00, "fontsize": 17, "linewidth": 2.6},
}

# --------------------------------------------------------------------------- #
# PER-STYLE COLORMAP BRIGHTNESS FLOOR
# --------------------------------------------------------------------------- #
# The low end of plasma (and viridis, magma, inferno) is near-black purple. On
# a white page that is the highest-contrast end of the ramp; on a dark slide it
# disappears into the background. So on the dark styles we refuse to sample
# below a floor, compressing the whole ramp into its brighter half:
#
#     x' = floor + x * (1 - floor)
#
# This is applied to EVERY cmap sample -- the automatic prop_cycle AND explicit
# get_cmap_colors(start=..., end=...) / plasma_color(x) calls -- so a script
# that hand-picks plasma_color(0.2) for a paper figure still gets a visible
# colour under conference_dark without changing a line. floor 0.0 is the
# identity, so the light styles are completely unaffected.
STYLE_CMAP_FLOOR = {
    "paper":            0.00,
    "light":            0.00,
    "conference_light": 0.00,
    "dark":             0.35,
    "conference_dark":  0.35,
    "talk":             0.35,
}

# The style most recently installed by apply_plot_style/set_plot_style. This is
# what makes scaled_figsize() and the cmap floor dynamic: a script writes its
# print figsize and colour picks once, and the active style decides how big the
# canvas is and how bright the ramp gets.
_ACTIVE = {"style": "paper", "scale": 1.0, "cmap_floor": 0.0}


def _record_active(style_norm):
    """Remember which style is installed, so the dynamic helpers follow it."""
    _ACTIVE["style"] = style_norm
    _ACTIVE["scale"] = float(
        STYLE_SIZING.get(style_norm, STYLE_SIZING["paper"])["scale"])
    _ACTIVE["cmap_floor"] = float(STYLE_CMAP_FLOOR.get(style_norm, 0.0))


# --------------------------------------------------------------------------- #
# THEME-AWARE INK
# --------------------------------------------------------------------------- #
# Figure code is normally written against a light background, so it names
# concrete light-theme colours: "k" for primary ink, greyscale strings ("0.5",
# "0.8") for guide lines and faint shading, "white" for open marker faces and
# annotation-box fills. Those are exactly wrong on a dark slide -- black curves
# vanish into the background and white boxes glare.
#
# theme_ink() maps one such literal onto the ACTIVE style:
#
#   * under paper / light / conference_light it is the IDENTITY, so a print
#     figure set renders byte-for-byte as it always has;
#   * under dark / conference_dark / talk it inverts greyscale luminance, so
#     "k" -> near-white ink, "0.8" (faint light guide) -> "0.2" (faint dark
#     guide), and "white" -> the style's surface colour.
#
# Named accent colours (hex literals, matplotlib colour names, RGBA tuples) are
# passed through untouched -- they carry meaning and are chosen per-figure.
DARK_STYLES = frozenset({"dark", "conference_dark", "talk"})

# Primary ink and surface (panel/legend/marker fill) per style. The dark values
# match the rcParams that set_plot_style installs, so remapped literals sit in
# the same family as the axis furniture drawn from the theme.
STYLE_INK = {
    "talk":            {"ink": TALK_INK, "surface": "#0B0A1A"},
    "dark":            {"ink": "#EAEAEA", "surface": "#111217"},
    "conference_dark": {"ink": "#EAEAEA", "surface": "#111217"},
}
_LIGHT_INK = {"ink": "k", "surface": "white"}


def style_is_dark(style=None):
    """True if the given (or active) style paints on a dark background."""
    name = normalise_plot_style(style, default="paper") if style is not None \
        else _ACTIVE["style"]
    return name in DARK_STYLES


def current_ink():
    """Primary ink colour of the active style ('k' on light backgrounds)."""
    return STYLE_INK.get(_ACTIVE["style"], _LIGHT_INK)["ink"]


def current_surface():
    """Panel/marker-fill colour of the active style ('white' on light)."""
    return STYLE_INK.get(_ACTIVE["style"], _LIGHT_INK)["surface"]


def theme_ink(c):
    """Map a light-theme ink/grey/white literal onto the active style."""
    if not style_is_dark():
        return c
    if c in ("k", "black"):
        return current_ink()
    if c in ("w", "white"):
        return current_surface()
    try:
        v = float(c)
    except (TypeError, ValueError):
        return c                      # named/hex accent colour -- leave alone
    # Invert luminance, clamped so nothing lands on pure black or pure white.
    return f"{min(max(1.0 - v, 0.08), 0.92):.2f}"


def relative_luminance(c):
    """WCAG relative luminance of any matplotlib colour spec, in [0, 1]."""
    r, g, b = mcolors.to_rgb(c)
    def _lin(u):
        return u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def theme_accent(c, *, min_luminance=0.30):
    """Keep a NAMED accent colour legible against the active background.

    theme_ink() handles greys and black/white, but figures also carry deliberate
    hex accents -- a dark gold "#8A6A00" caption, a brown "#B04B00" label -- that
    are chosen for contrast against WHITE. On a dark slide they disappear.

    On a dark style this lifts such a colour along its own hue (raising HSV
    value, then desaturating toward white if that is not enough) until it clears
    min_luminance. Colours that are already bright enough, and every colour on a
    light style, are returned untouched.
    """
    if not style_is_dark():
        return c
    if relative_luminance(c) >= min_luminance:
        return c
    h, s, v = mcolors.rgb_to_hsv(mcolors.to_rgb(c))
    for _ in range(24):
        if v < 1.0:
            v = min(1.0, v + 0.06)
        else:
            s = max(0.0, s - 0.06)          # out of value: desaturate to white
        out = mcolors.hsv_to_rgb((h, s, v))
        if relative_luminance(out) >= min_luminance:
            return mcolors.to_hex(out)
        if v >= 1.0 and s <= 0.0:
            break
    return mcolors.to_hex(mcolors.hsv_to_rgb((h, s, v)))


def theme_legend_kw(**overrides):
    """Legend styling (facecolor/edgecolor/framealpha) for the active style.

    Splat into ax.legend()/fig.legend() so legend boxes follow the theme
    instead of painting a white panel onto a dark slide.
    """
    if style_is_dark():
        out = dict(frameon=True, framealpha=0.55,
                   facecolor=current_surface(), edgecolor="0.45")
    else:
        out = dict(frameon=True, framealpha=0.6,
                   facecolor="white", edgecolor="0.7")
    out.update(overrides)
    return out


def current_cmap_floor():
    """Lowest cmap position the active style will sample (0.0 for print)."""
    return float(_ACTIVE["cmap_floor"])


def lift_cmap_x(x):
    """Compress a cmap position into the active style's visible range."""
    floor = current_cmap_floor()
    if floor <= 0.0:
        return float(x)
    return floor + float(x) * (1.0 - floor)


def style_sizing(style=None, **overrides):
    """Return {'scale', 'fontsize', 'linewidth'} for a style, with overrides.

    Pass a style name, or None to use the environment / 'paper' default.
    Keyword overrides win, so a script can keep its own print tuning:

        sizing = style_sizing("paper", linewidth=1.4)
    """
    style_norm = normalise_plot_style(style, default="paper")
    out = dict(STYLE_SIZING.get(style_norm, STYLE_SIZING["paper"]))
    out.update({k: v for k, v in overrides.items() if v is not None})
    return out


def current_style():
    """Canonical name of the style installed by the last apply/set call."""
    return _ACTIVE["style"]


def current_scale():
    """Canvas scale of the active style (1.0 for print)."""
    return float(_ACTIVE["scale"])


def scaled_figsize(width, height, *, style=None):
    """Scale a PRINT figsize onto the active (or given) style's canvas.

    Aspect ratio is preserved, so a script declares its figure once in print
    inches and every style renders it at the right physical size:

        fig, ax = plt.subplots(figsize=scaled_figsize(COL_W, 2.8))
    """
    s = style_sizing(style)["scale"] if style is not None else current_scale()
    return (float(width) * s, float(height) * s)


def normalise_plot_style(style=None, *, default="paper", env_var=STYLE_ENV_VAR):
    """Return the canonical style name, with environment override support."""
    requested = os.environ.get(env_var) or os.environ.get("PLOT_STYLE") or style or default
    style_norm = str(requested).strip().lower()
    style_norm = _STYLE_ALIASES.get(style_norm, style_norm)
    valid = {"paper", "conference_dark", "conference_light", "light", "dark", "talk"}
    if style_norm not in valid:
        allowed = ", ".join(STYLE_CHOICES)
        raise ValueError(
            f"Unknown plot style '{requested}'. Use one of: {allowed}. "
            f"Set {STYLE_ENV_VAR}=paper|conference_dark|conference_light to override scripts."
        )
    return style_norm


def add_style_argument(parser, *, default=None):
    """Add the standard repository-wide plotting style flag to an ArgumentParser."""
    parser.add_argument(
        "--style",
        choices=STYLE_CHOICES,
        default=default,
        help=(
            "Plot style. 'paper' is light/opaque; 'conference' and "
            "'conference_dark' are dark transparent; 'conference_light' is "
            "light transparent. Can also be set with TRINITY_PLOT_STYLE."
        ),
    )
    return parser


def apply_plot_style(
    style=None,
    *,
    font="Times New Roman",
    base_fontsize=None,
    linewidth=None,
    n_colors=6,
    cmap_name="plasma",
    min_cycle=256,
):
    """Apply a paper/conference plotting style with sensible defaults.

    Font size and line width default to this style's STYLE_SIZING entry, so
    switching style moves type and ink together. Pair with scaled_figsize()
    to move the canvas as well.
    """
    style_norm = normalise_plot_style(style, default="paper")
    sizing = STYLE_SIZING.get(style_norm, STYLE_SIZING["paper"])
    if style_norm == "paper":
        return set_paper_style(
            style="paper",
            font=font,
            base_fontsize=sizing["fontsize"] if base_fontsize is None else base_fontsize,
            linewidth=sizing["linewidth"] if linewidth is None else linewidth,
            n_colors=n_colors,
            cmap_name=cmap_name,
            min_cycle=min_cycle,
        )
    if style_norm == "talk":
        # Larger base than conference_dark: these are read from the back of a
        # lecture theatre, not off a printed column.
        #
        # Scripts that hard-code apply_plot_style("paper", base_fontsize=10)
        # would otherwise drag the talk style back down to print sizing when
        # TRINITY_PLOT_STYLE=talk is set from the environment, so an explicit
        # env override wins over the caller's argument here.
        _env_fs = os.environ.get("TRINITY_PLOT_BASE_FONTSIZE")
        _env_lw = os.environ.get("TRINITY_PLOT_LINEWIDTH")
        return set_plot_style(
            style="talk",
            font=font,
            base_fontsize=(float(_env_fs) if _env_fs
                           else (sizing["fontsize"] if base_fontsize is None else base_fontsize)),
            linewidth=(float(_env_lw) if _env_lw
                       else (sizing["linewidth"] if linewidth is None else linewidth)),
            n_colors=n_colors,
            cmap_name=cmap_name,
            min_cycle=min_cycle,
        )
    return set_plot_style(
        style=style_norm,
        font=font,
        base_fontsize=sizing["fontsize"] if base_fontsize is None else base_fontsize,
        linewidth=sizing["linewidth"] if linewidth is None else linewidth,
        n_colors=n_colors,
        cmap_name=cmap_name,
        min_cycle=min_cycle,
    )


def _colors_from_cmap(*, cmap, n):
    n = int(n)
    if n <= 0:
        return []
    if n == 1:
        return [cmap(lift_cmap_x(0.5))]
    xs = np.linspace(0.15, 0.95, n, endpoint=True)
    return [cmap(lift_cmap_x(x)) for x in xs]


def _distinct_hsv_colors(n, *, s=0.65, v=0.90, a=1.0, h0=0.0):
    n = int(n)
    if n <= 0:
        return []
    phi = 0.6180339887498949
    hs = (h0 + phi * np.arange(n, dtype=float)) % 1.0
    return [
        (*mcolors.hsv_to_rgb((float(h), float(s), float(v))), float(a))
        for h in hs
    ]


def _make_long_color_cycle(*, n_colors, cmap_name="plasma", min_cycle=256):
    n_colors = int(n_colors)
    cycle_len = int(max(min_cycle, max(1, n_colors)))
    cmap = plt.get_cmap(str(cmap_name))
    base_len = int(max(0, n_colors))
    base = _colors_from_cmap(cmap=cmap, n=base_len)

    extra_len = int(max(0, cycle_len - base_len))
    extra = _distinct_hsv_colors(extra_len, h0=0.15)

    return list(base) + list(extra)


def set_plot_style(
    style="light",
    font="Times New Roman",
    base_fontsize=15,
    linewidth=2.0,
    n_colors=6,
    cmap_name="plasma",
    min_cycle=256,
):
    style_norm = normalise_plot_style(style, default="light")
    _record_active(style_norm)
    colors = _make_long_color_cycle(n_colors=n_colors, cmap_name=cmap_name, min_cycle=min_cycle)

    # --- If dark mode: overwrite the first color with white ---
    if style_norm in {"dark", "conference_dark", "talk"}:
        colors[0] = (1.0, 1.0, 1.0, 1.0)   # RGBA white

    light = dict(
        figure_facecolor="#FFFFFF",
        axes_facecolor="#FFFFFF",
        axes_edgecolor="#262626",
        text_color="#262626",
        tick_color="#262626",
        grid_color="#CCCCCC",
    )
    dark = dict(
        figure_facecolor="#111217",
        axes_facecolor="#111217",
        axes_edgecolor="#EAEAEA",
        text_color="#EAEAEA",
        tick_color="#EAEAEA",
        grid_color="#555555",
    )
    paper = dict(
        figure_facecolor="#FFFFFF",
        axes_facecolor="#FFFFFF",
        axes_edgecolor="#000000",
        text_color="#000000",
        tick_color="#000000",
        grid_color="#AAAAAA",
    )

    if style_norm in {"light"}:
        theme = light
    elif style_norm == "conference_light":
        theme = light.copy()
        theme["figure_facecolor"] = "none"
        theme["axes_facecolor"] = "none"
    elif style_norm in {"dark", "conference_dark"}:
        theme = dark.copy()
        if style_norm == "conference_dark":
            theme["figure_facecolor"] = "none"
            theme["axes_facecolor"] = "none"
    elif style_norm == "talk":
        theme = dict(
            figure_facecolor="none",
            axes_facecolor="none",
            axes_edgecolor=TALK_INK_DIM,
            text_color=TALK_INK,
            tick_color=TALK_INK_DIM,
            grid_color=TALK_GRID,
        )
    elif style_norm == "paper":
        theme = paper
    else:
        raise ValueError(
            "Unknown style. Use one of: 'paper', 'conference', 'conference_dark', 'conference_light', 'dark_transparent', 'light_transparent', 'light', 'dark'."
        )

    is_transparent = theme["figure_facecolor"] == "none"

    plt.rcParams.update({
        # Figure & font
        "figure.dpi": 150,
        "figure.autolayout": True,
        "font.family": "serif",
        # Fallback chain: honour the requested font first (Times New Roman on
        # macOS / MikTeX / TeXLive Mac builds), then STIX Two Text and STIX
        # General (Times-clone shipped with matplotlib, present in every
        # matplotlib install including sandbox Linux), TeX Gyre Termes (Times
        # metrics, ships with TeX Live), Liberation Serif (Times metrics,
        # ships with most Linux distros), and finally DejaVu Serif as the
        # absolute fallback. This keeps embedded PDF fonts consistent across
        # render environments — the paper set always looks Times-like.
        "font.serif": [font, "STIX Two Text", "STIXGeneral", "TeX Gyre Termes",
                        "Liberation Serif", "DejaVu Serif"],
        "font.size": base_fontsize,

        "mathtext.fontset": "cm",

        # Axes & text colors
        "axes.facecolor": theme["axes_facecolor"],
        "figure.facecolor": theme["figure_facecolor"],
        "axes.edgecolor": theme["axes_edgecolor"],
        "axes.labelcolor": theme["text_color"],
        "axes.titlecolor": theme["text_color"],
        "text.color": theme["text_color"],
        "xtick.color": theme["tick_color"],
        "ytick.color": theme["tick_color"],
        "grid.color": theme["grid_color"],

        # Sizes
        "axes.titlesize": base_fontsize + 2,
        "axes.labelsize": base_fontsize + 1,
        "xtick.labelsize": base_fontsize - 1,
        "ytick.labelsize": base_fontsize - 1,

        # Lines & cycle
        "axes.prop_cycle": cycler(color=colors),
        "lines.linewidth": linewidth,
        "lines.markersize": 5,

        "patch.edgecolor": theme["text_color"],
        "patch.facecolor": theme["text_color"],

        # Grid
        "axes.grid": True,
        "grid.linestyle": "-",
        "grid.alpha": 0.3,

        # Legend
        "legend.frameon": False,
        "legend.fontsize": base_fontsize - 1,
        "legend.labelcolor": theme["text_color"],

        # Colormap
        "image.cmap": str(cmap_name),

        # Save
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": theme["figure_facecolor"],
        "savefig.edgecolor": theme["figure_facecolor"],
        "savefig.transparent": bool(is_transparent),
    })

    if style_norm in SANS_STYLES:
        # Slide styles render in a sans face. Math has to switch with it:
        # 'cm' is Computer Modern serif and clashes badly next to sans body
        # text, so the whole label reads as two different fonts spliced
        # together. 'dejavusans' is the sans-matched fontset and ships with
        # every matplotlib install, so this renders the same everywhere.
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": list(SANS_FONT_STACK),
            "mathtext.fontset": "dejavusans",
        })

    if style_norm == "talk":
        # Projection sizing. Ticks are bumped ABOVE the base rather than below
        # it (the paper/conference styles use base-1) because these are read at
        # distance; axis labels lead, tick labels are only 1pt down.
        plt.rcParams.update({
            "axes.titlesize": base_fontsize + 2,
            "axes.labelsize": base_fontsize + 2,
            "xtick.labelsize": base_fontsize,
            "ytick.labelsize": base_fontsize,
            "legend.fontsize": base_fontsize,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.minor.width": 1.0,
            "ytick.minor.width": 1.0,
            "xtick.major.size": 6.5,
            "ytick.major.size": 6.5,
            "xtick.minor.size": 3.5,
            "ytick.minor.size": 3.5,
            "lines.markersize": 7,
            "grid.alpha": 0.45,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.pad_inches": 0.06,
            # Legends need a hint of body behind them on a dark slide, but must
            # not paint a light box: a low-alpha dark patch keeps text legible
            # where it overlaps data without breaking transparency.
            "legend.frameon": True,
            "legend.framealpha": 0.55,
            "legend.facecolor": "#0B0A1A",
            "legend.edgecolor": TALK_GRID,
            "legend.labelcolor": TALK_INK,
            "patch.edgecolor": TALK_INK,
            "patch.facecolor": TALK_INK,
        })

    plt.set_cmap(str(cmap_name))


def get_cmap_colors(*, cmap_name="plasma", n=6, start=0.15, end=0.95):
    """Sample n colours from a colormap, lifted into the active style's range.

    start/end are given in PRINT terms; on a dark style they are compressed
    above the brightness floor so nothing lands in the invisible near-black end.
    """
    n = int(n)
    if n <= 0:
        return []
    cmap = plt.get_cmap(str(cmap_name))
    if n == 1:
        return [cmap(lift_cmap_x(0.5 * (start + end)))]
    xs = np.linspace(float(start), float(end), n, endpoint=True)
    return [cmap(lift_cmap_x(x)) for x in xs]


def plasma_colors(*, n=6, start=0.15, end=0.95):
    return get_cmap_colors(cmap_name="plasma", n=n, start=start, end=end)


def plasma_color(x):
    """Sample plasma at x, lifted into the active style's visible range."""
    return plt.get_cmap("plasma")(lift_cmap_x(x))


# --------------------------------------------------------------------------- #
# PAPER FIGURE TYPE SIZES (opt-in, added 27 Nov 2026)
# --------------------------------------------------------------------------- #
# One size per role for figures printed at their LaTeX width, so no figure script sets
# fontsize= or frameon= of its own. Each figure is saved at exactly its include width
# (PAPER_PAGE_WIDTH_IN), so these point sizes ARE the sizes on the page: LaTeX never rescales.
# set_paper_style() itself is unchanged (the EFT paper figures were made with its 11/9/9 pt
# defaults), so a project opts in with apply_paper_figure_sizes() after apply_plot_style("paper").
# Sizes in points on the printed page:
#     label       axis labels and colour-bar labels                 9
#     panel       panel letters and panel titles                    9   (alias title)
#     tick        tick labels and colour-bar ticks                  8
#     legend      legend text                                       7.5
#     cell        values printed in matrix or table cells           7.5
#     annotation  in-axes annotations: direct labels on curves,     6
#                 notes and arrows, value boxes, group labels
#     dense       alias of annotation (6, the floor)
# One size per role, consistent across the board: categorical tick labels are ticks (8), legends are never dense.
# Nothing printed may be below PAPER_MIN_PT.
PAPER_PAGE_WIDTH_IN = {"column": 3.375, "text": 7.0}   # revtex4-2 twocolumn: \columnwidth and \textwidth
PAPER_MIN_PT = 6.0
PAPER_FIGURE_SIZES = {"label": 9.0, "title": 9.0, "panel": 9.0, "tick": 8.0, "legend": 7.5, "cell": 7.5,
                      "annotation": 6.0, "dense": 6.0}
# One legend box everywhere: the rule, its edge colour and width, and its alpha.
PAPER_LEGEND_FRAME = {"edgecolor": "0.3", "facecolor": "white", "linewidth": 0.6, "alpha": 0.9}


def paper_size(role, fallback=None):
    """Point size of a paper-figure role while the paper style is active, else `fallback`.

    Use for the one off-rcParams role ("dense"): paper_size("dense", "x-small") keeps
    the slide styles on a relative size.
    """
    if _ACTIVE["style"] != "paper":
        return fallback
    return PAPER_FIGURE_SIZES[role]


def apply_paper_figure_sizes():
    """Install PAPER_FIGURE_SIZES and the legend box into rcParams (paper style only; a no-op on slide styles)."""
    if _ACTIVE["style"] != "paper":
        return
    z = PAPER_FIGURE_SIZES
    f = PAPER_LEGEND_FRAME
    plt.rcParams.update({
        "axes.labelsize": z["label"],
        "axes.titlesize": z["title"],
        "xtick.labelsize": z["tick"],
        "ytick.labelsize": z["tick"],
        "legend.fontsize": z["legend"],
        "legend.title_fontsize": z["legend"],
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": f["edgecolor"],
        "legend.facecolor": f["facecolor"],
        "legend.framealpha": f["alpha"],
    })


def paper_legend_kw(**overrides):
    """Legend keywords: the one paper box in the paper style, the themed box on every other style."""
    if _ACTIVE["style"] == "paper":
        out = dict(frameon=True, fancybox=False, edgecolor=PAPER_LEGEND_FRAME["edgecolor"],
                   facecolor=PAPER_LEGEND_FRAME["facecolor"], framealpha=PAPER_LEGEND_FRAME["alpha"])
        out.update(overrides)
        return out
    return theme_legend_kw(**overrides)


def harmonise_paper_legends(fig):
    """Give every legend in `fig` (axes legends and figure legends) the one paper frame: box on, same edge colour,
    line width and alpha. Called by save_paper_figure, so a figure script never styles a legend frame itself."""
    if _ACTIVE["style"] != "paper":
        return
    f = PAPER_LEGEND_FRAME
    legs = list(fig.legends)
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None:
            legs.append(lg)
    for lg in legs:
        lg.set_frame_on(True)
        fr = lg.get_frame()
        fr.set_boxstyle("square", pad=0.0)
        fr.set_edgecolor(f["edgecolor"])
        fr.set_facecolor(f["facecolor"])
        fr.set_linewidth(f["linewidth"])
        fr.set_alpha(f["alpha"])


def fit_figure_to_width(fig, width, *, pad=0.02, tol=0.002, max_iter=40):
    """Size `fig` so that its artists span exactly `width` inches, and return the crop box for saving.

    bbox_inches="tight" lets the saved width follow the artists, so every figure ends up a different width
    and LaTeX then rescales it (and its fonts) to the include width. Here the width is the fixed quantity:
    the canvas is scaled uniformly (aspect kept, fonts and line widths untouched) until the artists' extent
    plus `pad` on each side is `width` to within `tol` inches, so the file is written at `width` by
    construction. The only edit is the canvas size, so every plotted value is unchanged.
    Returns (bbox, k, residual): the exact-width crop box in inches, the scale applied to the script's
    figsize and the width error.
    """
    from matplotlib.transforms import Bbox
    w0, h0 = fig.get_size_inches()
    rend = fig.canvas.get_renderer()

    def extent(k):
        fig.set_size_inches(w0 * k, h0 * k)
        relayout = getattr(fig, "_paper_relayout", None)   # 30 Nov 2026: re-place measured legends at the final canvas size
        if relayout is not None:
            fig.canvas.draw()
            relayout(fig)
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        return bb, bb.width + 2 * pad - width

    k_prev, f_prev = None, None
    k = width / w0
    bb, f = extent(k)
    for _ in range(max_iter):
        if abs(f) <= tol:
            break
        if k_prev is None:
            slope = w0   # tight width grows roughly like the canvas width
        else:
            slope = (f - f_prev) / (k - k_prev) if abs(k - k_prev) > 1e-12 else w0
            if slope <= 0.2 * w0:
                slope = w0
        k_prev, f_prev = k, f
        k = k - f / slope
        bb, f = extent(k)
    box = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
    cx = 0.5 * (box.x0 + box.x1)
    box = Bbox.from_extents(cx - 0.5 * width, box.y0, cx + 0.5 * width, box.y1)   # exact width, tol absorbed
    return box, float(k), float(f)


def save_paper_figure(fig, path_no_ext, width, *, dpi=200, **kw):
    """Save `fig` as PDF and PNG at exactly `width` inches (PAPER_PAGE_WIDTH_IN["column"] or ["text"]).

    Legends get the one paper frame, the canvas is scaled until the artists span `width`
    (fit_figure_to_width), and the files are written with that box, so the PDF's natural width equals the
    LaTeX include width. Returns (width, height, k, residual).
    """
    harmonise_paper_legends(fig)
    box, k, res = fit_figure_to_width(fig, width)
    sk = current_savefig_kwargs(**kw)
    fig.savefig(f"{path_no_ext}.pdf", bbox_inches=box, pad_inches=0.0, **sk)
    fig.savefig(f"{path_no_ext}.png", dpi=dpi, bbox_inches=box, pad_inches=0.0, **sk)
    return box.width, box.height, k, res


def save_figure(fig, path_no_ext, *, dpi=200):
    fig.savefig(
        f"{path_no_ext}.png",
        dpi=dpi,
        transparent=bool(plt.rcParams.get("savefig.transparent", False)),
        facecolor=plt.rcParams.get("savefig.facecolor", "auto"),
        edgecolor=plt.rcParams.get("savefig.edgecolor", "auto"),
    )


def current_style_is_transparent():
    return bool(plt.rcParams.get("savefig.transparent", False))


def current_savefig_kwargs(**kwargs):
    """Return savefig kwargs consistent with the active Trinity style."""
    out = {
        "transparent": current_style_is_transparent(),
        "facecolor": plt.rcParams.get("savefig.facecolor", "auto"),
        "edgecolor": plt.rcParams.get("savefig.edgecolor", "auto"),
    }
    out.update(kwargs)
    return out


def set_paper_style(
    style=None,
    font="Times New Roman",
    base_fontsize=10,
    linewidth=1.5,
    n_colors=6,
    cmap_name="plasma",
    min_cycle=256,
    figure_width_inches=3.5,
):
    """
    Set publication-ready plot style with appropriate font sizes for journal figures.
    
    Parameters
    ----------
    font : str
        Font family (default: "Times New Roman")
    base_fontsize : float
        Base font size in points. For single-column figures (3.5"), use 8-10pt.
        For double-column figures (7"), use 9-11pt. (default: 10)
    linewidth : float
        Default line width (default: 1.5)
    n_colors : int
        Number of colors in the color cycle (default: 6)
    cmap_name : str
        Colormap name (default: "plasma")
    min_cycle : int
        Minimum color cycle length (default: 256)
    figure_width_inches : float
        Typical figure width for sizing reference. Single-column: 3.5", double-column: 7" (default: 3.5)
    
    Notes
    -----
    Font size guidelines for publication (assuming 3.5" single-column width):
    - Axis labels: 10-11 pt
    - Tick labels: 8-9 pt
    - Legend: 8-9 pt
    - Title (if used): 11-12 pt
    
    Colors are optimized for white backgrounds and print reproduction.
    """
    try:
        style_norm = normalise_plot_style(style, default="paper")
    except ValueError:
        # Backwards compatibility: before style selection was added, the first
        # positional argument to set_paper_style was the font name.
        if style is None:
            raise
        font = str(style)
        style_norm = normalise_plot_style(None, default="paper")
    _record_active(style_norm)
    if style_norm != "paper":
        set_plot_style(
            style=style_norm,
            font=font,
            base_fontsize=base_fontsize,
            linewidth=linewidth,
            n_colors=n_colors,
            cmap_name=cmap_name,
            min_cycle=min_cycle,
        )
        return

    set_plot_style(
        style=style_norm,
        font=font,
        base_fontsize=base_fontsize,
        linewidth=linewidth,
        n_colors=n_colors,
        cmap_name=cmap_name,
        min_cycle=min_cycle,
    )
    
    plt.rcParams.update({
        "figure.dpi": 300,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "savefig.dpi": 300,
    })


def annotate_auto_arrow(
    *,
    ax,
    text,
    xy,
    xytext,
    color=None,
    arrow_color=None,
    **kwargs,
):
    if color is None:
        color = plt.rcParams.get("text.color", "k")
    if arrow_color is None:
        arrow_color = color
    arrowprops = dict(kwargs.pop("arrowprops", {}) or {})
    arrowprops.setdefault("arrowstyle", "->")
    arrowprops.setdefault("color", arrow_color)
    arrowprops.setdefault("lw", plt.rcParams.get("lines.linewidth", 1.5))
    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        color=color,
        arrowprops=arrowprops,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# PART A ADDITIONS (30 Nov 2026): additive paper-figure helpers
# --------------------------------------------------------------------------- #
# Everything below is a new name. No existing function, size name, rcParam or default is touched, and nothing
# here is called by an existing function, so existing scripts render exactly as before. Helpers that place
# artists in figure coordinates register a relayout callback on fig._paper_relayout, which
# fit_figure_to_width() calls after each canvas resize (the 30 Nov 12:45 hook), so they are re-placed at the
# final canvas size. Use register_paper_relayout(), which chains with any callback already set.
import contextlib as _contextlib
import json as _json
import re as _re
import warnings as _warnings

# A1. Venue widths. Measured with figures/scripts/measure_widths.py (tectonic 0.17.0, 30 Nov 2026), copied from
# a venue-width table. load_venue_widths(path) refreshes it from a JSON file of the same form.
VENUE_WIDTHS_IN = {
    "revtex4-2_prd_twocolumn": {"column": 3.4039, "text": 7.0569},
    "revtex4-2_prl_twocolumn": {"column": 3.4039, "text": 7.0569},
    "revtex4-2_prd_onecolumn": {"column": 7.0569, "text": 7.0569},
    "revtex4-2_pre_twocolumn": {"column": 3.4039, "text": 7.0569},
    "mnras": {"column": 3.3762, "text": 7.0292},
    "aastex631_default": {"column": 7.1, "text": 7.1},
    "aastex631_manuscript": {"column": 7.1, "text": 7.1},
    "elsarticle_5p_twocolumn": {"column": 3.4869, "text": 7.2229},
    "elsarticle_review": {"column": 4.7738, "text": 4.7738},
    "beamer_169": {"column": 5.5118, "text": 5.5118},
    "beamer_43": {"column": 4.252, "text": 4.252},
    "article_11pt": {"column": 4.9813, "text": 4.9813},
    "a0poster": {"column": 44.8819, "text": 44.8819},
    "tikzposter": {"column": 33.1102, "text": 33.1102},
}


def load_venue_widths(path):
    """Refresh VENUE_WIDTHS_IN from a venue_widths.json (keys with columnwidth_in and textwidth_in). Returns the dict."""
    with open(path) as fh:
        raw = _json.load(fh)
    for key, v in raw.items():
        if isinstance(v, dict) and "columnwidth_in" in v and "textwidth_in" in v:
            VENUE_WIDTHS_IN[key] = {"column": float(v["columnwidth_in"]), "text": float(v["textwidth_in"])}
    return VENUE_WIDTHS_IN


def _venue_base_widths(venue):
    if venue is None:
        return PAPER_PAGE_WIDTH_IN
    if venue not in VENUE_WIDTHS_IN:
        raise KeyError(f"Unknown venue {venue!r}. Known: {', '.join(sorted(VENUE_WIDTHS_IN))}")
    return VENUE_WIDTHS_IN[venue]


def paper_width(span="column", venue=None):
    """Figure width in inches for a span. `span` is "column", "text", a number (fraction of the text width,
    0.48 means 0.48 textwidth) or a pair (fraction, "column" or "text") giving the fraction of that width.
    With venue=None the widths are PAPER_PAGE_WIDTH_IN, so paper_width("column") equals the current value.
    A venue key of VENUE_WIDTHS_IN gives the measured widths."""
    base = _venue_base_widths(venue)
    if isinstance(span, str):
        if span not in ("column", "text"):
            raise ValueError(f"span must be 'column', 'text', a fraction or (fraction, 'column'|'text'), got {span!r}")
        return float(base[span])
    if isinstance(span, (tuple, list)):
        if len(span) != 2:
            raise ValueError(f"A span pair is (fraction, 'column'|'text'), got {span!r}")
        frac, of = span
        if of not in ("column", "text"):
            raise ValueError(f"A span pair is (fraction, 'column'|'text'), got {span!r}")
        frac = float(frac)
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"span fraction must be in (0, 1], got {frac}")
        return frac * float(base[of])
    if isinstance(span, bool):
        raise ValueError(f"Invalid span {span!r}")
    frac = float(span)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"span fraction must be in (0, 1], got {frac}")
    return frac * float(base["text"])


# A2. Figure size from span and aspect.
def paper_figsize(span, aspect, venue=None):
    """(width, width * aspect) in inches, the width from paper_width(span, venue). aspect is height over width."""
    w = paper_width(span, venue)
    return (w, w * float(aspect))


def aspect_figsize(width, data_aspect, axes_frac=(1.0, 1.0)):
    """(width, height) for a map or image of fixed data aspect dy/dx (rules.md, recipe 3).
    axes_frac = (fx, fy) is the fraction of the width and of the height the axes occupy, colour bar included in fx.
    H = W * fx * data_aspect / fy."""
    fx, fy = axes_frac
    if fx <= 0 or fy <= 0:
        raise ValueError("axes_frac entries must be positive")
    return (float(width), float(width) * float(fx) * float(data_aspect) / float(fy))


# A3. Save by span.
def save_paper_figure_span(fig, path_no_ext, span="column", venue=None, **kw):
    """save_paper_figure at paper_width(span, venue). Returns (width, height, k, residual)."""
    return save_paper_figure(fig, path_no_ext, paper_width(span, venue), **kw)


# A4. Semantic palette registry. Empty until a paper loads one, so it affects nothing by default.
_PAPER_PALETTE = {}
_PALETTE_STYLE_KEYS = ("linestyle", "marker", "label")


def load_paper_palette(source):
    """Load the paper's semantic palette: a JSON path or a dict, name -> "#rrggbb" or name -> {"color": "#rrggbb",
    optional "linestyle", "marker", "label"}. Replaces the registry and returns it. A bad colour raises.
    (figure_check.py --palette reads the plain {name: "#rrggbb"} form.)"""
    if isinstance(source, dict):
        raw = source
    else:
        with open(source) as fh:
            raw = _json.load(fh)
    new = {}
    for name, v in raw.items():
        if str(name).startswith("_"):
            continue                       # "_comment" and similar
        entry = {"color": v} if isinstance(v, str) else dict(v)
        col = entry.get("color", entry.pop("hex", None))
        if col is None or not mcolors.is_color_like(col):
            raise ValueError(f"Palette entry {name!r} has no valid colour: {v!r}")
        entry["color"] = col
        bad = set(entry) - {"color", *_PALETTE_STYLE_KEYS}
        if bad:
            raise ValueError(f"Palette entry {name!r} has unknown fields {sorted(bad)}")
        new[str(name)] = entry
    _PAPER_PALETTE.clear()
    _PAPER_PALETTE.update(new)
    return dict(_PAPER_PALETTE)


def paper_palette_keys():
    """The semantic names in the loaded palette, in file order."""
    return list(_PAPER_PALETTE)


def _palette_entry(key):
    try:
        return _PAPER_PALETTE[key]
    except KeyError:
        known = ", ".join(_PAPER_PALETTE) or "none loaded, call load_paper_palette()"
        raise KeyError(f"Unknown paper palette key {key!r}. Known keys: {known}") from None


def paper_color(key):
    """Colour of a palette name. An unknown name raises KeyError, so a typo cannot give a new colour silently."""
    return _palette_entry(key)["color"]


def paper_style(key):
    """Keywords for ax.plot(**paper_style("best_fit")): color, plus linestyle, marker and label where the palette sets them."""
    e = _palette_entry(key)
    out = {"color": e["color"]}
    for k in _PALETTE_STYLE_KEYS:
        if k in e:
            out[k] = e[k]
    return out


# Relayout chaining (the fig._paper_relayout hook read by fit_figure_to_width).
def register_paper_relayout(fig, fn):
    """Add `fn(fig)` to the callbacks fit_figure_to_width calls after each canvas resize. Chains with any callback
    already on fig._paper_relayout, which runs first."""
    prev = getattr(fig, "_paper_relayout", None)
    if prev is None:
        fig._paper_relayout = fn
    else:
        def chained(f, _prev=prev, _fn=fn):
            _prev(f)
            _fn(f)
        fig._paper_relayout = chained
    return fn


def _paper_role_size(role, rc_key):
    """Point size of a paper role, or the matching rcParam on non-paper styles."""
    return paper_size(role, plt.rcParams[rc_key])


# A5. Layout helpers.
def paper_colorbar(fig, mappable, ax, location="right", *, label=None, **kw):
    """Colour bar that takes its room from `ax`, so the total width is unchanged (rules.md, recipe 1).
    Tick and label sizes come from the paper style (tick 8, label 9 pt) and are not overridden per figure.
    fraction=0.05 and pad=0.02 are defaults that kw can replace. Returns the colour bar."""
    kw.setdefault("fraction", 0.05)
    kw.setdefault("pad", 0.02)
    cb = fig.colorbar(mappable, ax=ax, location=location, **kw)
    cb.ax.tick_params(labelsize=_paper_role_size("tick", "xtick.labelsize"))
    if label is not None:
        cb.set_label(label, fontsize=_paper_role_size("label", "axes.labelsize"))
    return cb


def _unique_handles(fig):
    seen, hs, ls = set(), [], []
    for ax in fig.axes:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll and not ll.startswith("_") and ll not in seen:
                seen.add(ll)
                hs.append(hh)
                ls.append(ll)
    return hs, ls


def paper_legend_outside(fig, handles=None, labels=None, *, ncol=3, dense=False, location="top", gap_in=0.04, **kw):
    """One figure legend outside the axes, above (location="top") or below ("bottom") them (rules.md, recipe 2).
    The legend uses the paper frame (paper_legend_kw) and the legend size, or the dense size with dense=True
    (avoid dense=True while the house rule is that legends are never dense).
    It is anchored a fixed `gap_in` inches from the axes' tight box (tick labels, axis labels and titles included) and
    centred on the axes, and it is re-anchored by the relayout hook at the final canvas size. Handles default to the unique labelled artists of all axes. Returns the legend.
    """
    if location not in ("top", "bottom"):
        raise ValueError("location must be 'top' or 'bottom'")
    if handles is None:
        handles, labels = _unique_handles(fig)
    role = "dense" if dense else "legend"
    opts = paper_legend_kw(**kw)
    opts.setdefault("fontsize", _paper_role_size(role, "legend.fontsize"))
    loc = "lower center" if location == "top" else "upper center"
    leg = fig.legend(handles, labels, loc=loc, ncol=ncol, bbox_to_anchor=(0.5, 0.5), bbox_transform=fig.transFigure,
                     **opts)

    def _place(f, _leg=leg):
        axes = [a for a in f.axes if a.get_visible()]
        if not axes:
            return
        rend = f.canvas.get_renderer()
        inv = f.transFigure.inverted()
        pos = [a.get_position() for a in axes]
        # The gap is measured from the axes' tight box (tick labels, axis labels and titles included), so a
        # bottom legend clears the x label. Figure legends are not part of an axes' tight box.
        tight = [inv.transform_bbox(a.get_tightbbox(rend)) for a in axes]
        x = 0.5 * (min(p.x0 for p in pos) + max(p.x1 for p in pos))
        gap = gap_in / f.get_size_inches()[1]
        y = max(b.y1 for b in tight) + gap if location == "top" else min(b.y0 for b in tight) - gap
        _leg.set_bbox_to_anchor((x, y), transform=f.transFigure)

    _place(fig)
    register_paper_relayout(fig, _place)
    return leg


def direct_label(ax, line_or_xy, text, *, offset_pt=3.0, ha="left", va="center", **kw):
    """Label a curve in place of a legend entry (rules.md, recipe 5). `line_or_xy` is a Line2D, whose colour is used and
    whose last finite point is the anchor, or an (x, y) pair in data coordinates. The text is the "annotation" size of
    PAPER_FIGURE_SIZES (direct labels on curves are annotations, whatever that step is set to), offset
    `offset_pt` points to the right, and it is an annotation in offset points, so it needs no relayout."""
    if hasattr(line_or_xy, "get_xydata"):
        xy = np.asarray(line_or_xy.get_xydata(), float)
        good = np.isfinite(xy).all(axis=1)
        if not good.any():
            raise ValueError("direct_label: the line has no finite points")
        x, y = xy[good][-1]
        kw.setdefault("color", line_or_xy.get_color())
    else:
        x, y = line_or_xy
    kw.setdefault("fontsize", _paper_role_size("annotation", "legend.fontsize"))
    return ax.annotate(text, xy=(x, y), xytext=(offset_pt, 0.0), textcoords="offset points", ha=ha, va=va,
                       annotation_clip=False, **kw)


def panel_labels(axs, style="(a)", *, loc=(0.03, 0.97), ha="left", va="top", **kw):
    """Panel letters, the APS (OFFICIAL) marking, at the label size in the same corner of every panel.
    style: "(a)", "a)", "a", "(A)", "A)" or "A". Returns the Text objects, in axes order."""
    forms = {"(a)": "({})", "a)": "{})", "a": "{}", "(A)": "({})", "A)": "{})", "A": "{}"}
    if style not in forms:
        raise ValueError(f"panel label style must be one of {sorted(forms)}, got {style!r}")
    upper = style.upper() == style
    flat = list(np.atleast_1d(axs).ravel()) if not hasattr(axs, "transAxes") else [axs]
    kw.setdefault("fontsize", _paper_role_size("panel", "axes.titlesize"))
    out = []
    for i, ax in enumerate(flat):
        ch = chr(ord("A" if upper else "a") + i)
        out.append(ax.text(loc[0], loc[1], forms[style].format(ch), transform=ax.transAxes, ha=ha, va=va, **kw))
    return out


def paper_inset(ax, rect, *, max_ticks=3, **kw):
    """Inset axes with dense tick labels (6 pt) and at most `max_ticks` ticks per axis (rules.md, recipe 6).
    rect is [x0, y0, w, h] in axes fractions. For a log inset call plain_log_ticks(inset, ...) afterwards."""
    from matplotlib import ticker
    axin = ax.inset_axes(rect, **kw)
    axin.tick_params(labelsize=_paper_role_size("dense", "xtick.labelsize"))
    n = max(int(max_ticks) - 1, 1)
    axin.xaxis.set_major_locator(ticker.MaxNLocator(nbins=n))
    axin.yaxis.set_major_locator(ticker.MaxNLocator(nbins=n))
    return axin


def plain_log_formatter():
    """Formatter giving plain decimals (0.1, 1, 10) on a log axis, which avoids the 0.7 script size (recipe 7)."""
    from matplotlib import ticker
    return ticker.FuncFormatter(lambda v, _pos: f"{v:g}")


def sparse_log_locator(n=4):
    """Major locator with at most about `n` ticks on a log axis (recipe 7)."""
    from matplotlib import ticker
    return ticker.LogLocator(numticks=int(n))


def plain_log_ticks(ax, axis="x", n=4):
    """Apply sparse_log_locator and plain_log_formatter to the x or y axis (or "both") of a log-scaled `ax`."""
    names = ("x", "y") if axis == "both" else (axis,)
    for nm in names:
        if nm not in ("x", "y"):
            raise ValueError("axis must be 'x', 'y' or 'both'")
        ax_ = ax.xaxis if nm == "x" else ax.yaxis
        ax_.set_major_locator(sparse_log_locator(n))
        ax_.set_major_formatter(plain_log_formatter())


# A6. Maths scripts.
def _mathtext_shrink_module():
    try:
        import matplotlib._mathtext as _mt
        _ = _mt.SHRINK_FACTOR
        return _mt
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("matplotlib._mathtext.SHRINK_FACTOR is missing: this matplotlib has changed its "
                           "private mathtext constant, so paper_mathtext_shrink cannot be used. "
                           "Use plain labels or a larger base size instead (rules.md, section 3).") from exc


@_contextlib.contextmanager
def paper_mathtext_shrink(ratio=0.85):
    """Opt-in context manager setting matplotlib's mathtext script ratio (private constant SHRINK_FACTOR, 0.7 by
    default) for the drawing done inside it, then restoring it. Mathtext is parsed and cached at draw time, so
    draw and save inside the block. Raises RuntimeError if matplotlib no longer has the constant."""
    mt = _mathtext_shrink_module()
    old = mt.SHRINK_FACTOR
    mt.SHRINK_FACTOR = float(ratio)
    try:
        yield float(ratio)
    finally:
        mt.SHRINK_FACTOR = old


def min_base_for_scripts(min_pt=None, ratio=0.7):
    """Smallest base size in points whose sub- and superscripts print at `min_pt` or more (8.571 for 6 pt at 0.7)."""
    return (PAPER_MIN_PT if min_pt is None else float(min_pt)) / float(ratio)


_MATH_SCRIPT_RE = _re.compile(r"\$[^$]*[_^][^$]*\$")


def audit_paper_fonts(fig, min_pt=None, ratio=None, *, verbose=True):
    """Report text below the printed-size floor in `fig`. Prints and returns a list of findings, never raises.
    Each finding is a dict with kind "small_text" (font size under min_pt) or "math_script_below_minimum" (a mathtext
    string with _ or ^ whose font size times the script ratio is under min_pt), plus text, size and printed_pt.
    ratio defaults to the active mathtext script ratio (0.7). Draws the figure once to fill in tick labels."""
    from matplotlib.text import Text
    floor = PAPER_MIN_PT if min_pt is None else float(min_pt)
    findings = []
    try:
        if ratio is None:
            ratio = float(getattr(__import__("matplotlib._mathtext", fromlist=["x"]), "SHRINK_FACTOR", 0.7))
        try:
            fig.canvas.draw()
        except Exception:
            pass
        for t in fig.findobj(Text):
            s = t.get_text()
            if not t.get_visible() or not s.strip():
                continue
            size = float(t.get_fontsize())
            if size < floor - 1e-9:
                findings.append({"kind": "small_text", "text": s[:50], "size": size, "printed_pt": size})
            if _MATH_SCRIPT_RE.search(s) and size * ratio < floor - 1e-9:
                findings.append({"kind": "math_script_below_minimum", "text": s[:50], "size": size,
                                 "printed_pt": round(size * ratio, 2)})
    except Exception as exc:  # an audit must never stop a script
        findings.append({"kind": "audit_error", "text": repr(exc), "size": None, "printed_pt": None})
    if verbose:
        for f in findings:
            print(f"audit_paper_fonts: {f['kind']}: {f['text']!r} size {f['size']} prints {f['printed_pt']} pt "
                  f"(floor {floor})")
        if not findings:
            print(f"audit_paper_fonts: nothing below {floor} pt")
    return findings


# A7. Fit report.
def fit_report(fig, path_no_ext, width, *, manifest=None, k_range=(0.85, 1.2), **kw):
    """save_paper_figure plus a record in a JSON manifest: {figure, width, height, k, residual} per figure, the entry
    for a figure name replaced when it is saved again. The manifest defaults to fit_report.json beside the figure.
    Warns if the canvas scale k is outside k_range (rules.md, section 1). Returns what save_paper_figure returns:
    (width, height, k, residual)."""
    w, h, k, res = save_paper_figure(fig, path_no_ext, width, **kw)
    name = os.path.basename(str(path_no_ext))
    path = manifest or os.path.join(os.path.dirname(os.path.abspath(str(path_no_ext))), "fit_report.json")
    try:
        with open(path) as fh:
            rows = _json.load(fh)
        if not isinstance(rows, list):
            rows = []
    except (OSError, ValueError):
        rows = []
    rows = [r for r in rows if r.get("figure") != name]
    rows.append({"figure": name, "width": float(w), "height": float(h), "k": float(k), "residual": float(res)})
    with open(path, "w") as fh:
        _json.dump(rows, fh, indent=1)
    if not (k_range[0] <= k <= k_range[1]):
        _warnings.warn(f"fit_report: {name} was scaled by k={k:.3f}, outside {k_range}. Redesign the figsize so k "
                       f"stays near 1 (rules.md, section 1).", stacklevel=2)
    return w, h, k, res


# A8. Optional PDF fonts (opt-in; only if the journal asks for embedded TrueType).
def apply_paper_pdf_settings():
    """Opt-in: embed TrueType (Type 42) in PDF and keep text as text in SVG. Not called by anything here."""
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
