
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

# ── Styling ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "monospace",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.spines.left": False,
    "axes.grid":        True,
    "grid.color":       "#f0f0f0",
    "grid.linewidth":   0.8,
    "figure.facecolor": "#fafafa",
    "axes.facecolor":   "#fafafa",
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
})

# ── Regression coefficients ────────────────────────────────────────────────────

# Model A orig: simple listing day (N=141, R2=0.623)
MODEL_A_ORIG = {
    "intercept":    0.21058,
    "Subscription": 0.00453,   # *** p<0.001
    "VIX":         -0.00851,   # *   p<0.05
}

# Model A quality: quality-adjusted listing day (N=97, R2=0.722)
MODEL_A_QUAL = {
    "intercept":    -0.55108,
    "Subscription":  0.00451,  # *** p<0.001
    "VIX":          -0.01741,  # *** p<0.001
}

# Model B sub-formula: 1-Year Return (N=91, R2=0.295)
MODEL_B_1Y = {
    "intercept":  -0.03621,
    "ROCE":        0.03786,    # *** p<0.001
    "D/E Ratio":   0.28618,    # **  p<0.01
}

# Model B sub-formula: 3-Year Return (N=73, R2=0.206)
MODEL_B_3Y = {
    "intercept":  0.7859,
    "ROCE":       0.06674,     # **  p<0.01
    "D/E Ratio":  0.50757,     # .   p<0.10 (user-requested)
}

# Score normalisation ranges (calibrated from dataset return distribution)
RANGES = {
    "listing":   (-0.30, 1.50),
    "long_term": (-0.50, 5.00),   # blended 1Y/3Y midpoint range
}

VERDICTS = [
    (80, "STRONG BUY", "#1a7a4a"),
    (65, "BUY",        "#3a7d1e"),
    (50, "MODERATE",   "#c07d00"),
    (35, "WEAK",       "#c0502b"),
    (0,  "AVOID",      "#a32d2d"),
]


# ── Core formula functions ─────────────────────────────────────────────────────

def compute_listing_score(inputs, weights):
    """
    Model A: Listing Day Gain — blended 40% orig + 60% quality.
    inputs keys : Subscription, VIX
    weights keys: Subscription, VIX  (apply to quality sub-formula)
    Returns     : raw (decimal return), contributions (dict), score (0-100)
    """
    sub = inputs["Subscription"]
    vix = inputs["VIX"]

    raw_orig = (MODEL_A_ORIG["intercept"]
                + MODEL_A_ORIG["Subscription"] * sub
                + MODEL_A_ORIG["VIX"]          * vix)

    qual_map     = {"Subscription": MODEL_A_QUAL["Subscription"] * sub,
                    "VIX":          MODEL_A_QUAL["VIX"]          * vix}
    contributions = {k: v * weights[k] for k, v in qual_map.items()}
    raw_qual     = MODEL_A_QUAL["intercept"] + sum(contributions.values())

    raw = 0.4 * raw_orig + 0.6 * raw_qual
    return raw, contributions, normalise(raw, *RANGES["listing"])


def compute_longterm_score(inputs, weights, blend_1y, blend_3y):
    """
    Model B: Long-Term — blended 1-Year and 3-Year sub-formulas.
    inputs keys : ROCE, D/E Ratio
    weights keys: ROCE, D/E Ratio  (same weights applied to both sub-formulas)
    blend_1y    : proportion of 1Y score in final blend (e.g. 0.5)
    blend_3y    : proportion of 3Y score in final blend (e.g. 0.5)
    Returns     : raw (decimal return), contributions (dict), score (0-100),
                  raw_1y (float), raw_3y (float)
    """
    roce     = inputs["ROCE"]
    de       = inputs["D/E Ratio"]

    # 1-Year sub-formula
    map_1y   = {"ROCE": MODEL_B_1Y["ROCE"] * roce,
                "D/E Ratio": MODEL_B_1Y["D/E Ratio"] * de}
    cont_1y  = {k: v * weights[k] for k, v in map_1y.items()}
    raw_1y   = MODEL_B_1Y["intercept"] + sum(cont_1y.values())

    # 3-Year sub-formula
    map_3y   = {"ROCE": MODEL_B_3Y["ROCE"] * roce,
                "D/E Ratio": MODEL_B_3Y["D/E Ratio"] * de}
    cont_3y  = {k: v * weights[k] for k, v in map_3y.items()}
    raw_3y   = MODEL_B_3Y["intercept"] + sum(cont_3y.values())

    # Blend
    raw      = blend_1y * raw_1y + blend_3y * raw_3y

    # Show blended contributions in chart
    contributions = {k: blend_1y * cont_1y[k] + blend_3y * cont_3y[k]
                     for k in cont_1y}

    return raw, contributions, normalise(raw, *RANGES["long_term"]), raw_1y, raw_3y


# ── Helpers ────────────────────────────────────────────────────────────────────

def normalise(raw, lo, hi):
    return int(np.clip((raw - lo) / (hi - lo) * 100, 0, 100))

def get_verdict(score):
    for threshold, label, color in VERDICTS:
        if score >= threshold:
            return label, color
    return "AVOID", "#a32d2d"

def divider(char="─", width=62):
    print(char * width)

def section(title):
    print(f"\n{'─'*62}")
    print(f"  {title}")
    print(f"{'─'*62}")

def ask(prompt, dtype=float, allow_negative=True):
    """Validated single-value prompt — retries on bad input."""
    while True:
        try:
            val = dtype(input(f"  {prompt}: ").strip())
            if not allow_negative and val < 0:
                print("    [!] Must be >= 0. Try again.")
                continue
            return val
        except ValueError:
            print("    [!] Invalid — please enter a number.")

def ask_weights(params_with_hints, model_name):
    """
    Prompt for integer weights per parameter. Repeats until sum == 100.
    Returns dict of {param: proportion} e.g. {"ROCE": 0.7}
    """
    print("  Significance:  *** very strong  ** strong  * moderate  . marginal\n")
    while True:
        weights_raw = {}
        for param, hint in params_with_hints:
            weights_raw[param] = ask(f"  {param:<22} [{hint:^12}]  weight",
                                     dtype=int, allow_negative=False)
        total = sum(weights_raw.values())
        if total == 100:
            print(f"\n  Weights sum to 100.\n")
            return {k: v / 100.0 for k, v in weights_raw.items()}
        print(f"\n  [!] Weights sum to {total}, not 100. Re-enter {model_name} weights.\n")


# ── Console output ─────────────────────────────────────────────────────────────

def print_summary(results_a, results_b, blend_1y, blend_3y,
                  raw_1y, raw_3y, score_1y, score_3y):
    print(f"\n{'='*62}")
    print("  RESULTS SUMMARY")
    print(f"{'='*62}")
    rows = []
    for label, (raw, _, score) in [("Model A  Listing Day", results_a),
                                    ("Model B  Long-Term",   results_b)]:
        verdict, _ = get_verdict(score)
        rows.append({"Model": label,
                     "Predicted Return": f"{raw*100:.1f}%",
                     "Score (0-100)": score,
                     "Verdict": verdict})
    print(pd.DataFrame(rows).set_index("Model").to_string())

    print(f"\n{'─'*62}")
    print("  MODEL B BREAKDOWN")
    print(f"{'─'*62}")
    print(f"  1-Year sub-score  ({int(blend_1y*100)}% weight):  "
          f"{score_1y}/100  |  predicted {raw_1y*100:.1f}%")
    print(f"  3-Year sub-score  ({int(blend_3y*100)}% weight):  "
          f"{score_3y}/100  |  predicted {raw_3y*100:.1f}%")

    print(f"\n{'='*62}")
    print("  PARAMETER CONTRIBUTIONS (weighted, percentage points)")
    print(f"{'='*62}")
    _, contribs_a, _ = results_a
    _, contribs_b, _ = results_b
    all_params = sorted(set(list(contribs_a.keys()) + list(contribs_b.keys())))
    rows2 = [{"Parameter": p,
              "Model A (Listing)": f"{contribs_a.get(p,0)*100:+.3f}pp",
              "Model B (LT)":      f"{contribs_b.get(p,0)*100:+.3f}pp"}
             for p in all_params]
    print(pd.DataFrame(rows2).set_index("Parameter").to_string())
    print()


# ── Visualisation ──────────────────────────────────────────────────────────────

def draw_dial(ax, score, verdict, color, title):
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.3, 1.3)
    ax.set_aspect("equal"); ax.axis("off")
    for (lo, hi), zc in zip([(0,35),(35,50),(50,65),(65,80),(80,100)],
                             ["#fdf0f0","#fdf5ec","#fdfbec","#f0faf4","#e6f7ef"]):
        ax.add_patch(mpatches.Wedge((0,0), 1.1, 180-hi*1.8, 180-lo*1.8,
                                    width=0.25, facecolor=zc,
                                    edgecolor="#e8e8e8", lw=0.5))
    ax.add_patch(mpatches.Wedge((0,0), 1.1, 180-score*1.8, 180,
                                 width=0.25, facecolor=color,
                                 alpha=0.85, edgecolor="none"))
    ang = np.radians(180 - score * 1.8)
    ax.plot([0, 0.85*np.cos(ang)], [0, 0.85*np.sin(ang)], color=color, lw=2.5)
    ax.add_patch(plt.Circle((0,0), 0.07, color=color, zorder=5))
    ax.text(0,  0.38, str(score), ha="center", va="center",
            fontsize=28, fontweight="bold", color=color)
    ax.text(0,  0.18, "/ 100",  ha="center", va="center", fontsize=9, color="#999")
    ax.text(0, -0.12, verdict,  ha="center", va="center",
            fontsize=10, fontweight="bold", color=color)
    ax.set_title(title, fontsize=10, pad=8, color="#555")


def draw_bars(ax, contributions, title):
    params = list(contributions.keys())
    values = [v * 100 for v in contributions.values()]
    colors = ["#1a7a4a" if v >= 0 else "#c0502b" for v in values]
    bars   = ax.barh(params, values, color=colors, height=0.45,
                     edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(val + (0.002 if val >= 0 else -0.002),
                bar.get_y() + bar.get_height()/2,
                f"{val:+.3f}pp", va="center",
                ha="left" if val >= 0 else "right", fontsize=9, color="#444")
    ax.axvline(0, color="#aaa", lw=0.8, linestyle="--")
    ax.set_title(title, fontsize=10, pad=8, color="#555")
    ax.set_xlabel("Contribution (percentage points)", fontsize=8)
    ax.tick_params(axis="y", labelsize=9)
    ax.invert_yaxis()


def draw_formula_a(ax, inputs, raw, score):
    i = inputs
    raw_orig = (MODEL_A_ORIG["intercept"]
                + MODEL_A_ORIG["Subscription"] * i["Subscription"]
                + MODEL_A_ORIG["VIX"]          * i["VIX"])
    raw_qual = (MODEL_A_QUAL["intercept"]
                + MODEL_A_QUAL["Subscription"] * i["Subscription"]
                + MODEL_A_QUAL["VIX"]          * i["VIX"])
    lines = [
        "Model A  —  Listing Day (40% orig + 60% quality)",
        "",
        "  orig    =  0.21058",
        f"    + 0.00453 x {i['Subscription']:.0f}  [Subscription ***]",
        f"    - 0.00851 x {i['VIX']:.1f}  [VIX *]",
        f"  = {raw_orig:.4f}",
        "",
        "  quality = -0.55108",
        f"    + 0.00451 x {i['Subscription']:.0f}  [Subscription ***]",
        f"    - 0.01741 x {i['VIX']:.1f}  [VIX ***]",
        f"  = {raw_qual:.4f}",
        "",
        f"  blended = 0.4 x {raw_orig:.4f} + 0.6 x {raw_qual:.4f}",
        f"          = {raw:.4f}  ->  Score: {score}/100",
    ]
    ax.axis("off")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, va="top", ha="left", fontfamily="monospace", color="#333",
            linespacing=1.8,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f3f3",
                      edgecolor="#ddd", linewidth=0.8))


def draw_formula_b(ax, inputs, raw, score, raw_1y, raw_3y, blend_1y, blend_3y):
    i = inputs
    lines = [
        f"Model B  —  Long-Term  ({int(blend_1y*100)}% 1Y + {int(blend_3y*100)}% 3Y)",
        "",
        "  1-Year sub-formula:",
        "    -0.03621",
        f"    + 0.03786 x {i['ROCE']:.1f}  [ROCE ***]",
        f"    + 0.28618 x {i['D/E Ratio']:.2f}  [D/E Ratio **]",
        f"    = {raw_1y:.4f}",
        "",
        "  3-Year sub-formula:",
        "    +0.7859",
        f"    + 0.06674 x {i['ROCE']:.1f}  [ROCE **]",
        f"    + 0.50757 x {i['D/E Ratio']:.2f}  [D/E Ratio .]",
        f"    = {raw_3y:.4f}",
        "",
        f"  blended = {blend_1y} x {raw_1y:.4f} + {blend_3y} x {raw_3y:.4f}",
        f"          = {raw:.4f}  ->  Score: {score}/100",
    ]
    ax.axis("off")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, va="top", ha="left", fontfamily="monospace", color="#333",
            linespacing=1.8,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f3f3",
                      edgecolor="#ddd", linewidth=0.8))


def plot_all(inputs, results_a, results_b, raw_1y, raw_3y, blend_1y, blend_3y):
    raw_a, contribs_a, score_a = results_a
    raw_b, contribs_b, score_b = results_b
    verdict_a, color_a = get_verdict(score_a)
    verdict_b, color_b = get_verdict(score_b)

    fig = plt.figure(figsize=(16, 13), facecolor="#fafafa")
    fig.suptitle(
        "IPO Scorer  |  Model A: Listing Day  |  Model B: Long-Term  "
        "|  409 Indian IPOs, FY2007-2024",
        fontsize=12, fontweight="bold", y=0.98, color="#222")

    outer = GridSpec(1, 2, figure=fig, wspace=0.42,
                     left=0.04, right=0.97, top=0.93, bottom=0.04)

    # ── Model A column ────────────────────────────────────────────────────────
    inner_a = outer[0].subgridspec(3, 1, height_ratios=[1, 0.7, 1.5], hspace=0.55)
    draw_dial(fig.add_subplot(inner_a[0]), score_a, verdict_a, color_a,
              f"Model A  —  Listing Day  |  {raw_a*100:.1f}%")
    draw_bars(fig.add_subplot(inner_a[1]), contribs_a, "Weighted contributions")
    draw_formula_a(fig.add_subplot(inner_a[2]), inputs, raw_a, score_a)

    # ── Model B column ────────────────────────────────────────────────────────
    inner_b = outer[1].subgridspec(3, 1, height_ratios=[1, 0.7, 1.5], hspace=0.55)
    draw_dial(fig.add_subplot(inner_b[0]), score_b, verdict_b, color_b,
              f"Model B  —  Long-Term  |  {raw_b*100:.1f}%")
    draw_bars(fig.add_subplot(inner_b[1]), contribs_b, "Weighted contributions")
    draw_formula_b(fig.add_subplot(inner_b[2]), inputs, raw_b, score_b,
                   raw_1y, raw_3y, blend_1y, blend_3y)

    plt.savefig("ipo_scorer_output.png", dpi=150,
                bbox_inches="tight", facecolor="#fafafa")
    print("  Chart saved -> ipo_scorer_output.png")
    plt.show()


# ── Interactive form ───────────────────────────────────────────────────────────

def collect_inputs():
    """
    Two models, four unique inputs total.

    Model A (Listing Day) : Subscription, VIX
    Model B (Long-Term)   : ROCE, D/E Ratio
    """
    print("\n")
    divider("=")
    print("  IPO HORIZON SCORER")
    print("  OLS Regression  |  409 Indian IPOs  |  NSE/BSE FY2007-2024")
    print("  Significant parameters only (p<0.05, plus D/E in 3Y by override)")
    divider("=")
    print()
    print("  Model A  Listing Day  (blended 40% orig + 60% quality)")
    print("    orig:    0.21058  + 0.00453*Sub  - 0.00851*VIX")
    print("    quality: -0.55108 + 0.00451*Sub  - 0.01741*VIX")
    print()
    print("  Model B  Long-Term  (fixed 50% 1Y + 50% 3Y blend)")
    print("    1Y:  -0.03621 + 0.03786*ROCE + 0.28618*D/E")
    print("    3Y:   0.7859  + 0.06674*ROCE + 0.50757*D/E")
    divider("-")
    print("  Enter values below. Decimals use a dot (e.g. 0.25).\n")

    # ── Inputs ────────────────────────────────────────────────────────────────
    section("INPUTS  —  Model A: Subscription, VIX  |  Model B: ROCE, D/E Ratio")
    subscription = ask("Subscription (x)               e.g. 50",   allow_negative=False)
    vix          = ask("VIX at IPO date                e.g. 16.0", allow_negative=False)
    roce         = ask("ROCE (%)                       e.g. 18.0")
    de_ratio     = ask("D/E Ratio                      e.g. 0.50",  allow_negative=False)

    inputs_listing = {"Subscription": subscription, "VIX":      vix}
    inputs_lt      = {"ROCE":         roce,          "D/E Ratio": de_ratio}
    inputs_display = {**inputs_listing, **inputs_lt}

    # 1-Year and 3-Year are equally weighted at 50/50 (fixed)
    blend_1y = 0.5
    blend_3y = 0.5

    # ── Weights ────────────────────────────────────────────────────────────────
    section("PARAMETER WEIGHTS")
    print("  Enter a weight (0-100) per parameter for each model.")
    print("  Weights within each model must sum to 100.\n")

    divider()
    print("  MODEL A  —  Listing Day Gain")
    print("  Weights apply to the quality sub-formula (60% of blend).")
    divider()
    w_listing = ask_weights([
        ("Subscription", "*** p<0.001"),
        ("VIX",          "*** p<0.001"),
    ], "Model A")

    divider()
    print("  MODEL B  —  Long-Term")
    print("  Same weights applied to both 1-Year and 3-Year sub-formulas.")
    divider()
    w_lt = ask_weights([
        ("ROCE",      "*** / **   "),
        ("D/E Ratio", "** / .     "),
    ], "Model B")

    return (inputs_listing, inputs_lt, inputs_display,
            w_listing, w_lt, blend_1y, blend_3y)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    (inputs_l, inputs_lt, inputs_display,
     w_listing, w_lt, blend_1y, blend_3y) = collect_inputs()

    section("RUNNING MODELS")
    raw_a, contribs_a, score_a = compute_listing_score(inputs_l, w_listing)

    raw_b, contribs_b, score_b, raw_1y, raw_3y = compute_longterm_score(
        inputs_lt, w_lt, blend_1y, blend_3y)

    score_1y = normalise(raw_1y, *RANGES["long_term"])
    score_3y = normalise(raw_3y, *RANGES["long_term"])

    results_a = (raw_a, contribs_a, score_a)
    results_b = (raw_b, contribs_b, score_b)

    print_summary(results_a, results_b, blend_1y, blend_3y,
                  raw_1y, raw_3y, score_1y, score_3y)
    print("  Generating charts...")
    plot_all(inputs_display, results_a, results_b,
             raw_1y, raw_3y, blend_1y, blend_3y)


if __name__ == "__main__":
    main()
