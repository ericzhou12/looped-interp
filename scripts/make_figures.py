"""Draw the README figures. Every plotted number is read from the tables in docs/MAC_LOG.md.

Nothing is typed in here twice: ``table()`` finds a log entry by its heading and returns
its markdown table, so a figure cannot drift from the log. The only numbers in this file
that are not in a log table are axis limits and the 0% at dose 0, which holds by definition.

    pip install -e ".[figures]"
    python scripts/make_figures.py            # writes docs/figures/*.svg, light and dark

``loops`` is a hand-laid-out diagram, ``final-pass`` and ``ouro`` are results.
"""

from __future__ import annotations

import argparse
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "docs" / "MAC_LOG.md"
OUT = ROOT / "docs" / "figures"

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", line="#818b98", box="#f6f8fa", bg="#ffffff",
                  blue="#0969da", purple="#8250df", orange="#bc4c00", green="#1a7f37", grey="#818b98"),
    "dark": dict(text="#f0f6fc", muted="#9198a1", line="#7d8590", box="#151b23", bg="#0d1117",
                 blue="#4493f8", purple="#ab7df8", orange="#f0883e", green="#3fb950", grey="#7d8590"),
}


# --------------------------------------------------------------------------
# Reading the log
# --------------------------------------------------------------------------
def table(entry: str, column: str, log: str | None = None) -> dict[str, dict[str, str]]:
    """The first table under the heading containing ``entry`` that has a ``column``.

    Returns ``{first cell of the row: {column name: cell}}``.
    """
    log = LOG.read_text() if log is None else log
    sections = [s for s in re.split(r"^## ", log, flags=re.M)[1:] if entry in s.split("\n", 1)[0]]
    if len(sections) != 1:
        raise ValueError(f"{len(sections)} log entries match {entry!r}, expected 1")
    for block in re.findall(r"(?:^\|.*\n?)+", sections[0], flags=re.M):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block.strip().split("\n")]
        if column in rows[0]:
            return {r[0]: dict(zip(rows[0], r)) for r in rows[2:]}
    raise ValueError(f"no table with column {column!r} under {entry!r}")


def num(cell: str) -> float:
    """First number in a cell: ``0.500 ± 0.005`` -> 0.5, ``83.9%`` -> 83.9."""
    return float(re.search(r"-?\d+(?:\.\d+)?", cell.replace(",", "")).group())


def two_dp(v: float) -> str:
    """Two decimals, halves rounded up as a reader would (0.865 -> 0.87)."""
    return str(Decimal(str(v)).quantize(Decimal("0.01"), ROUND_HALF_UP))


def final_pass_data() -> dict:
    t = table("final-pass vector carries over", "GSM8K reference")
    sets = ["WikiText", "GSM8K reference", "GSM8K generated"]
    other = {"WikiText": "2 passes + WikiText's vector",
             "GSM8K reference": "2 passes + GSM8K reference vector",
             "GSM8K generated": "2 passes + GSM8K generated vector"}
    kl = {s: {"pass1": num(t["Stop after pass 1"][s]),
              "pass2": num(t["Stop after pass 2"][s]),
              "random": num(t["2 passes + random vector (mean of 5)"][s]),
              "own": num(t["2 passes + this dataset's vector"][s]),
              "other": [num(t[other[o]][s]) for o in sets if o != s]} for s in sets}
    d = table('how the "final pass" vector acts', "Recovered")
    dose = sorted((num(k.split(" x ")[1]), num(v["Recovered"])) for k, v in d.items() if k.startswith("shift x "))
    return {"kl": kl, "dose": sorted(dose + [(0.0, 0.0)])}


def ouro_data() -> dict:
    entry = "SAE pilot at three dictionary sizes"
    m = table(entry, "Trained on")
    loops = [f"Loop {k}" for k in range(1, 5)]
    lr = table(entry, "Loss recovered, shared")
    sizes = [k for k in lr if k[0].isdigit()]
    paper = next(k for k in lr if k.startswith("Li et al."))
    return {
        "fvu": [[num(m[i][j]) for j in loops] for i in loops],
        "sizes": [num(k) for k in sizes],
        "shared": [num(lr[k]["Loss recovered, shared"]) for k in sizes],
        "per_loop": [num(lr[k]["Loss recovered, per-loop"]) for k in sizes],
        "paper_size": num(paper.split(",", 1)[1]),
        "paper_shared": num(lr[paper]["Loss recovered, shared"]),
        "paper_per_loop": num(lr[paper]["Loss recovered, per-loop"]),
    }


# --------------------------------------------------------------------------
# Result figures
# --------------------------------------------------------------------------
def _style(c):
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({
        "svg.fonttype": "path", "svg.hashsalt": "looped-interp", "font.family": "DejaVu Sans",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "text.color": c["text"], "axes.labelcolor": c["text"], "axes.titlecolor": c["text"],
        "axes.edgecolor": c["line"], "xtick.color": c["line"], "ytick.color": c["line"],
        "xtick.labelcolor": c["text"], "ytick.labelcolor": c["text"], "axes.facecolor": "none", "figure.facecolor": "none",
        "savefig.facecolor": "none", "axes.titlepad": 10,
    })


def draw_final_pass(c):
    import matplotlib.pyplot as plt

    _style(c)
    data = final_pass_data()
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.3), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.45]})
    rows = [("stop after pass 1", "pass1"), ("stop after pass 2", "pass2"), ("2 passes + random vector", "random"),
            ("2 passes + final-pass vector", "own"), ("… measured on other text", "other")]
    for ax, (name, kl) in zip(axes[:3], data["kl"].items()):
        for y, (_, key) in enumerate(rows):
            vals = kl[key] if isinstance(kl[key], list) else [kl[key]]
            col = c["orange"] if key in ("own", "other") else c["grey"]
            ax.hlines(y, 0, max(vals), color=col, lw=2.5, zorder=1)
            ax.plot(vals, [y] * len(vals), "o", color=col, ms=7, zorder=2,
                    mfc=c["bg"] if key == "other" else col, mew=1.6)
            ax.text(max(vals) + 0.05, y, " / ".join(dict.fromkeys(map(two_dp, vals))), va="center", fontsize=9)
        ax.set(xlim=(0, 1.25), ylim=(4.6, -0.6), xticks=[0, 0.5, 1.0])
        ax.set_yticks(range(5), [r[0] for r in rows] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title({"GSM8K reference": "GSM8K, reference\nsolutions", "WikiText": "WikiText\nprose",
                      "GSM8K generated": "GSM8K, model's\nown answers"}[name])
    axes[1].set_xlabel("KL from the full 3-pass model (nats, lower = closer)")

    ax = axes[3]
    xs, ys = zip(*data["dose"])
    ax.axhline(100, color=c["line"], lw=1, ls=(0, (4, 3)))
    ax.axhline(0, color=c["line"], lw=1, ls=(0, (4, 3)))
    ax.plot(xs, ys, "-o", color=c["orange"], lw=2, ms=6)
    ax.text(3.15, 104, "full 3-pass model", ha="right", va="bottom", fontsize=9, color=c["muted"])
    ax.text(3.15, -5, "2 passes, unedited", ha="right", va="top", fontsize=9, color=c["muted"])
    ax.set(xlim=(-1.2, 3.2), ylim=(-92, 125), xticks=[-1, 0, 1, 2, 3], yticks=[-50, 0, 50, 100],
           xlabel="multiple of the vector added", ylabel="share of loss gap closed (%)")
    ax.set_title("Dose response,\nWikiText")
    return fig


def draw_ouro(c):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _style(c)
    d = ouro_data()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.5]})
    cmap = LinearSegmentedColormap.from_list("seq", ["#ddeafb", "#0a3069"])
    a.imshow(d["fvu"], cmap=cmap, vmin=0.15, vmax=0.85)
    for i, row in enumerate(d["fvu"]):
        for j, v in enumerate(row):
            a.text(j, i, two_dp(v), ha="center", va="center", color="#ffffff" if v > 0.45 else "#1f2328")
    a.set_xticks(range(4), range(1, 5)); a.set_yticks(range(4), range(1, 5))
    a.set(xlabel="evaluated on loop", ylabel="SAE trained on loop")
    a.set_title("Variance unexplained (FVU)\n8,192 features")
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)

    for key, col, mk, label, dy in [("per_loop", c["blue"], "o", "four per-loop SAEs", 1), ("shared", c["orange"], "s", "one shared SAE", -1)]:
        b.plot(d["sizes"], d[key], "-" + mk, color=col, lw=2, ms=6)
        b.text(2048 * 1.04, d[key][0] + (0.006 if dy > 0 else -0.004), label, color=col, va="bottom" if dy > 0 else "top", ha="left")
        b.plot(d["paper_size"], d["paper_" + key], mk, color=col, ms=7, mfc=c["bg"], mew=1.6)
        b.annotate(f"Li et al. {'per-loop' if key == 'per_loop' else 'shared'}", (d["paper_size"], d["paper_" + key]),
                   xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=c["muted"])
    b.set_xscale("log", base=2)
    b.set_xticks([2048, 4096, 8192, 16384, 32768], ["2,048", "4,096", "8,192", "16,384", "32,768"])
    b.set(xlim=(1750, 40000), ylim=(0.765, 0.84), yticks=[0.77, 0.79, 0.81, 0.83],
          xlabel="dictionary size (features)", ylabel="loss recovered")
    b.set_title("Pilot (filled) against the published\nfull-size result (open)")
    return fig


# --------------------------------------------------------------------------
# Diagram
# --------------------------------------------------------------------------
def loops_svg(c) -> str:
    out = []
    add = out.append
    W, H = 1000, 676

    def text(x, y, s, size=15, fill="text", anchor="middle", weight="400"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c[fill]}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def box(x, y, w, h, lines, stroke="line", sub=None):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{c["box"]}" stroke="{c[stroke]}" stroke-width="1.5"/>')
        if sub:
            text(x + w / 2, y + h / 2 - 3, lines, 16, weight="600")
            text(x + w / 2, y + h / 2 + 17, sub, 13, "muted")
        else:
            text(x + w / 2, y + h / 2 + 5, lines, 15)

    def path(d, col="line", dash=False, head=True, width=1.8):
        add(f'<path d="{d}" fill="none" stroke="{c[col]}" stroke-width="{width}"'
            + (' stroke-dasharray="4 4"' if dash else "") + (f' marker-end="url(#h-{col})"' if head else "") + "/>")

    COL = {1: "blue", 2: "green", 3: "purple", 4: "orange", 5: "muted"}

    def tag(x, y, n):
        add(f'<circle cx="{x}" cy="{y}" r="11" fill="{c[COL[n]]}"/>'
            f'<text x="{x}" y="{y + 5}" font-size="14" font-weight="700" fill="{c["bg"]}" text-anchor="middle">{n}</text>')

    # a: carried state
    text(20, 28, "Ouro-1.4B: the state is carried round", 18, anchor="start", weight="600")
    text(980, 28, "same 24 layers, 4 loops", 14, "muted", "end")
    y, h, mid = 72, 62, 103
    box(20, y, 80, h, "embed")
    loops = [150, 340, 530, 720]
    path(f"M100 {mid}H146")
    for k, x in enumerate(loops):
        n = x + 155 if k < 3 else 870
        box(x, y, 120, h, f"loop {k + 1}", sub="24 layers")
        path(f"M{x + 120} {mid}H{n - 14}", head=False)
        path(f"M{n + 12} {mid}H{(loops[k + 1] if k < 3 else 900) - 4}")
        path(f"M{n} {mid + 12}V178", "green", dash=True)
        add(f'<circle cx="{n}" cy="{mid}" r="12" fill="{c["box"]}" stroke="{c["line"]}" stroke-width="1.5"/>')
        text(n, mid + 5, "N", 13)
        box(n - 36, 182, 72, 28, "token", stroke="green")
        tag(n - 36, 182, 2)
    box(900, y, 80, h, "head")
    tag(125, 82, 1); tag(281, 78, 1); tag(471, 78, 4)
    path("M342 144V152H458V144", "purple", head=False)
    text(411, 172, "out − in", 13, "muted")
    tag(369, 168, 3)

    # b: restart plus message
    add(f'<path d="M20 244H980" stroke="{c["line"]}" stroke-width="1" opacity=".45"/>')
    text(20, 280, "Inkling 2 Mini: every pass restarts, and only a message gets through", 18, anchor="start", weight="600")
    text(980, 280, "same 12 core layers, 3 passes", 14, "muted", "end")
    y, h = 346, 66
    box(20, y, 100, h, "prelude", sub="layers 0–5")
    passes = [190, 430, 670]
    path(f"M70 {y}V320H745", head=False)
    for p, x in enumerate(passes):
        path(f"M{x + 75} 320V{y - 4}")
        box(x, y, 150, h, f"pass {p + 1}", sub="layers 6–17")
        if p < 2:
            path(f"M{x + 150} 366H{x + 164}", "green", dash=True, head=False)
            box(x + 164, 352, 58, 28, "exit", stroke="green")
            tag(x + 164, 352, 2)
            path(f"M{x + 125} {y + h}V456H{x + 153}")
            box(x + 157, 436, 76, 40, "message")
            tag(x + 177, 430, 1); tag(x + 213, 430, 4)
            path(f"M{x + 233} 456H{x + 265}V{y + h + 4}")
            tag(x + 265, 456, 5)
    path(f"M820 {y + h / 2}H876")
    box(880, y, 100, h, "coda", sub="layers 18–23")

    # key
    add(f'<path d="M20 506H980" stroke="{c["line"]}" stroke-width="1" opacity=".45"/>')
    key = [(1, "Tap", "read the state at each loop boundary, or the message between passes"),
           (2, "Lens / exit", "decode every loop with the model's own head; stop after any pass and run the coda"),
           (3, "SAE", "sparse dictionary on what a loop writes: its output minus its input"),
           (4, "Edit", "change a loop's output or the message, then measure what the next loop does with it"),
           (5, "Gates", "record or replay the learned gates that blend the message in")]
    for i, (n, name, s) in enumerate(key):
        yy = 534 + 29 * i
        tag(32, yy, n)
        text(54, yy + 5, name, 15, anchor="start", weight="600")
        text(150, yy + 5, s, 15, "muted", "start")

    heads = "".join(f'<marker id="h-{k}" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="6" markerHeight="6" orient="auto">'
                    f'<path d="M0 0L8 4L0 8z" fill="{c[k]}"/></marker>' for k in ("line", "green"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f"<title>How Ouro and Inkling 2 Mini loop, and where each tool attaches</title><defs>{heads}</defs>\n"
            + "\n".join(out) + "\n</svg>\n")


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    for theme, c in THEMES.items():
        (OUT / f"loops-{theme}.svg").write_text(loops_svg(c))
        for name, draw in [("final-pass", draw_final_pass), ("ouro", draw_ouro)]:
            fig = draw(c)
            fig.savefig(OUT / f"{name}-{theme}.svg", metadata={"Date": None})
            plt.close(fig)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
