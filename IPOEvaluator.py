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

# Model A: Short Term Return (N=141, R2=0.623)
# Significant: Subscription (p=0.000 ***), VIX (p=0.013 *)
MODEL_A = {
    "intercept":    0.21058,
    "Subscription": 0.00453,   # *** p<0.001
    "VIX":         -0.00851,   # *   p<0.05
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

# Score normalisation ranges
# Model A: -15% = 0/100, 0% = 20/100, 30% = 60/100, 60% = 100/100
# Model B: calibrated against dataset blended return distribution
#           low end ~60%, median ~270%, top ~480%
#           -20% = 0/100 (floor), 250% = 100/100 (ceiling)
RANGES = {
    "listing":   (-0.15, 0.60),
    "long_term": (-0.20, 2.50),
}

VERDICTS = [
    (80, "STRONG BUY", "#1a7a4a"),
    (65, "BUY",        "#3a7d1e"),
    (50, "MODERATE",   "#c07d00"),
    (35, "WEAK",       "#c0502b"),
    (0,  "AVOID",      "#a32d2d"),
]


# ── Core formula functions ─────────────────────────────────────────────────────

def compute_listing_score(inputs):
    """
    Model A: Short Term Return.
    Formula: 0.21058 + 0.00453*Subscription - 0.00851*VIX
    Bar chart shows the true contribution of each parameter in pp.
    """
    sub = inputs["Subscription"]
    vix = inputs["VIX"]

    contributions = {
        "Subscription": MODEL_A["Subscription"] * sub,
        "VIX":          MODEL_A["VIX"]          * vix,
    }
    raw   = MODEL_A["intercept"] + sum(contributions.values())
    score = normalise(raw, *RANGES["listing"])
    return raw, contributions, score


def compute_longterm_score(inputs):
    """
    Model B: Long-Term Return (50% 1Y + 50% 3Y).
    Formula: 0.5*(1Y intercept + ROCE_1y*ROCE + DE_1y*DE)
           + 0.5*(3Y intercept + ROCE_3y*ROCE + DE_3y*DE)
    Bar chart shows the true blended contribution of each parameter in pp.
    """
    roce = inputs["ROCE"]
    de   = inputs["D/E Ratio"]

    raw_1y = MODEL_B_1Y["intercept"] + MODEL_B_1Y["ROCE"]*roce + MODEL_B_1Y["D/E Ratio"]*de
    raw_3y = MODEL_B_3Y["intercept"] + MODEL_B_3Y["ROCE"]*roce + MODEL_B_3Y["D/E Ratio"]*de
    raw    = 0.5 * raw_1y + 0.5 * raw_3y
    score  = normalise(raw, *RANGES["long_term"])

    contributions = {
        "ROCE":      (MODEL_B_1Y["ROCE"]      * roce * 0.5 +
                      MODEL_B_3Y["ROCE"]      * roce * 0.5),
        "D/E Ratio": (MODEL_B_1Y["D/E Ratio"] * de   * 0.5 +
                      MODEL_B_3Y["D/E Ratio"] * de   * 0.5),
    }
    return raw, contributions, score, raw_1y, raw_3y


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

# ── Console output ─────────────────────────────────────────────────────────────

def print_summary(results_a, results_b, raw_1y, raw_3y):
    print(f"\n{'='*62}")
    print("  RESULTS SUMMARY")
    print(f"{'='*62}")
    rows = []
    for label, (raw, _, score) in [("Model A  Short Term", results_a),
                                    ("Model B  Long-Term",  results_b)]:
        verdict, _ = get_verdict(score)
        rows.append({"Model": label,
                     "Predicted Return": f"{raw*100:.1f}%",
                     "Score (0-100)": score,
                     "Verdict": verdict})
    print(pd.DataFrame(rows).set_index("Model").to_string())

    print(f"\n{'─'*62}")
    print("  MODEL B  —  HORIZON BREAKDOWN")
    print(f"{'─'*62}")
    print(f"  1-Year predicted return: {raw_1y*100:.1f}%")
    print(f"  3-Year predicted return: {raw_3y*100:.1f}%")

    print(f"\n{'='*62}")
    print("  PARAMETER CONTRIBUTIONS (true, percentage points)")
    print(f"{'='*62}")
    _, contribs_a, _ = results_a
    _, contribs_b, _ = results_b
    all_params = sorted(set(list(contribs_a.keys()) + list(contribs_b.keys())))
    rows2 = [{"Parameter": p,
              "Model A (ST)": f"{contribs_a.get(p,0)*100:+.3f}pp",
              "Model B (LT)": f"{contribs_b.get(p,0)*100:+.3f}pp"}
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
    contrib_sub = MODEL_A["Subscription"] * i["Subscription"]
    contrib_vix = MODEL_A["VIX"]          * i["VIX"]
    lines = [
        "Model A  —  Short Term Return",
        "",
        "  0.21058 (intercept)",
        f"  + 0.00453 x {i['Subscription']:.0f}  =  {contrib_sub*100:+.2f}pp  [Subscription ***]",
        f"  - 0.00851 x {i['VIX']:.1f}   =  {contrib_vix*100:+.2f}pp  [VIX *]",
        "",
        f"  Raw return: {raw*100:.2f}%",
        f"  Score:      {score} / 100",
    ]
    ax.axis("off")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8.5, va="top", ha="left", fontfamily="monospace", color="#333",
            linespacing=1.9,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f3f3",
                      edgecolor="#ddd", linewidth=0.8))


def draw_formula_b(ax, inputs, raw, score, raw_1y, raw_3y):
    i = inputs
    contrib_roce = (MODEL_B_1Y["ROCE"]*i["ROCE"]*0.5 +
                    MODEL_B_3Y["ROCE"]*i["ROCE"]*0.5)
    contrib_de   = (MODEL_B_1Y["D/E Ratio"]*i["D/E Ratio"]*0.5 +
                    MODEL_B_3Y["D/E Ratio"]*i["D/E Ratio"]*0.5)
    lines = [
        "Model B  —  Long-Term (50% 1Y + 50% 3Y)",
        "",
        f"  1Y: -0.03621 + 0.03786x{i['ROCE']:.1f} + 0.28618x{i['D/E Ratio']:.2f}",
        f"    = {raw_1y*100:.2f}%",
        f"  3Y:  0.7859  + 0.06674x{i['ROCE']:.1f} + 0.50757x{i['D/E Ratio']:.2f}",
        f"    = {raw_3y*100:.2f}%",
        "",
        f"  Blended return: {raw*100:.2f}%",
        f"  Score:          {score} / 100",
        "",
        f"  ROCE contribution:      {contrib_roce*100:+.2f}pp  [***/**]",
        f"  D/E Ratio contribution: {contrib_de*100:+.2f}pp  [** /. ]",
    ]
    ax.axis("off")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, va="top", ha="left", fontfamily="monospace", color="#333",
            linespacing=1.8,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f3f3",
                      edgecolor="#ddd", linewidth=0.8))


def plot_all(inputs, results_a, results_b, raw_1y, raw_3y):
    raw_a, contribs_a, score_a = results_a
    raw_b, contribs_b, score_b = results_b
    verdict_a, color_a = get_verdict(score_a)
    verdict_b, color_b = get_verdict(score_b)

    fig = plt.figure(figsize=(16, 13), facecolor="#fafafa")
    fig.suptitle(
        "IPO Scorer  |  Model A: Short Term Return  |  Model B: Long-Term  "
        "|  409 Indian IPOs, FY2007-2024",
        fontsize=12, fontweight="bold", y=0.98, color="#222")

    outer = GridSpec(1, 2, figure=fig, wspace=0.42,
                     left=0.04, right=0.97, top=0.93, bottom=0.04)

    inner_a = outer[0].subgridspec(3, 1, height_ratios=[1, 0.7, 1.5], hspace=0.55)
    draw_dial(fig.add_subplot(inner_a[0]), score_a, verdict_a, color_a,
              f"Model A  —  Short Term Return  |  {raw_a*100:.1f}%")
    draw_bars(fig.add_subplot(inner_a[1]), contribs_a, "True parameter contributions (pp)")
    draw_formula_a(fig.add_subplot(inner_a[2]), inputs, raw_a, score_a)

    inner_b = outer[1].subgridspec(3, 1, height_ratios=[1, 0.7, 1.5], hspace=0.55)
    draw_dial(fig.add_subplot(inner_b[0]), score_b, verdict_b, color_b,
              f"Model B  —  Long-Term  |  {raw_b*100:.1f}%")
    draw_bars(fig.add_subplot(inner_b[1]), contribs_b, "True parameter contributions (pp)")
    draw_formula_b(fig.add_subplot(inner_b[2]), inputs, raw_b, score_b, raw_1y, raw_3y)

    plt.savefig("ipo_scorer_output.png", dpi=150,
                bbox_inches="tight", facecolor="#fafafa")
    print("  Chart saved -> ipo_scorer_output.png")
    plt.show()


# ── Interactive form ───────────────────────────────────────────────────────────

def collect_inputs():
    """
    Two models, four unique inputs. No weights — scores and bar charts
    are driven purely by the regression coefficients.
    """
    print("\n")
    divider("=")
    print("  IPO HORIZON SCORER")
    print("  OLS Regression  |  409 Indian IPOs  |  NSE/BSE FY2007-2024")
    print("  Significant parameters only (p<0.05, plus D/E in 3Y by override)")
    divider("=")
    print()
    print("  Model A  Short Term Return  (N=141, R2=0.623)")
    print("    0.21058 + 0.00453*Subscription - 0.00851*VIX")
    print()
    print("  Model B  Long-Term  (50% 1Y + 50% 3Y)")
    print("    1Y:  -0.03621 + 0.03786*ROCE + 0.28618*D/E")
    print("    3Y:   0.7859  + 0.06674*ROCE + 0.50757*D/E")
    divider("-")
    print("  Enter values below. Decimals use a dot (e.g. 0.25).\n")

    section("INPUTS  —  Model A: Subscription, VIX  |  Model B: ROCE, D/E Ratio")
    subscription = ask("Subscription (x)               e.g. 50",   allow_negative=False)
    vix          = ask("VIX at IPO date                e.g. 16.0", allow_negative=False)
    roce         = ask("ROCE (%)                       e.g. 18.0")
    de_ratio     = ask("D/E Ratio                      e.g. 0.50",  allow_negative=False)

    inputs_listing = {"Subscription": subscription, "VIX":       vix}
    inputs_lt      = {"ROCE":         roce,          "D/E Ratio": de_ratio}
    inputs_display = {**inputs_listing, **inputs_lt}

    return inputs_listing, inputs_lt, inputs_display


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    inputs_l, inputs_lt, inputs_display = collect_inputs()

    section("RUNNING MODELS")
    raw_a, contribs_a, score_a = compute_listing_score(inputs_l)
    raw_b, contribs_b, score_b, raw_1y, raw_3y = compute_longterm_score(inputs_lt)

    results_a = (raw_a, contribs_a, score_a)
    results_b = (raw_b, contribs_b, score_b)

    print_summary(results_a, results_b, raw_1y, raw_3y)
    print("  Generating charts...")
    plot_all(inputs_display, results_a, results_b, raw_1y, raw_3y)


if __name__ == "__main__":
    main()
