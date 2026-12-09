"""Estilo dos gráficos: perfil "artigo" (16 cm, 8 pt) e "slides" (15 pt)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

# cores das comunidades (sempre nesta ordem)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600",
       "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
OTHER = "#b3b3b3"
INK = "#191919"
INK2 = "#5c5c5c"
GRID = "#e7e7e7"
AXIS = "#9a9a9a"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#f2f2f2", "#257de0"

# estratégias de espalhamento em cinza: (cor, marcador, traço)
STRATEGY_STYLE = {
    "maior participação": ("#191919", "o", "-"),
    "betweenness alta e pouco populares": ("#4d4d4d", "s", "-"),
    "maior betweenness": ("#6e6e6e", "^", "--"),
    "maior grau": ("#8c8c8c", "D", "--"),
    "mais populares": ("#a6a6a6", "v", "-."),
    "aleatória": ("#c4c4c4", "x", ":"),
}

PROFILES = {
    "artigo": {"width": 6.3, "font": 8, "small": 7, "lw": 1.3, "ms": 3.5, "dpi": 300},
    "slides": {"width": 11.5, "font": 15, "small": 13, "lw": 2.4, "ms": 7, "dpi": 150},
}
style = dict(PROFILES["artigo"])   # valores do perfil atual
currentProfile = "artigo"


def apply(profile="artigo"):
    global currentProfile
    currentProfile = profile
    style.clear()
    style.update(PROFILES[profile])
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": style["dpi"], "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "DejaVu Sans", "font.size": style["font"],
        "axes.labelsize": style["font"], "axes.titlesize": style["font"], "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "xtick.labelsize": style["small"], "ytick.labelsize": style["small"],
        "legend.fontsize": style["small"], "legend.frameon": False, "legend.handlelength": 1.6,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "legend.labelcolor": INK,
        "lines.linewidth": style["lw"], "lines.markersize": style["ms"],
        "axes.prop_cycle": matplotlib.cycler(color=CAT),
        "axes.formatter.use_mathtext": True, "mathtext.default": "regular",
    })


def newFigure(nrows=1, ncols=1, height=None, **kwargs):
    h = height if height is not None else style["width"] * 0.36 * nrows
    if currentProfile == "slides" and height is None:
        h = min(6.2, h * 1.1)
    return plt.subplots(nrows, ncols, figsize=(style["width"], h), **kwargs)


def num(x, digits=2):
    """Número com vírgula decimal."""
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}".replace(".", ",") + "%"


class CommaFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        text = super().__call__(x, pos)
        # no mathtext, "{,}" evita o espaço depois da vírgula
        return text.replace(".", "{,}") if text.startswith("$") else text.replace(".", ",")


def useCommaOnAxes(figure):
    for ax in figure.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                formatter = CommaFormatter(useMathText=True)
                formatter.set_powerlimits((-3, 5))
                axis.set_major_formatter(formatter)


def panel(ax, letter, text=""):
    ax.set_title(f"({letter}) {text}".strip())


def divergingCmap():
    return LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])


def sequentialCmap():
    return LinearSegmentedColormap.from_list("seq", ["#f4f9ff"] + SEQ)


def communityColor(comm):
    return CAT[comm] if 0 <= comm < len(CAT) else OTHER


def save(figure, path):
    useCommaOnAxes(figure)
    figure.savefig(path)
    plt.close(figure)
