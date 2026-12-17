"""Week 3: merge golden sweep (10k) + board sweep (1000) + Vivado power -> tables and figure.

Inputs : results/sweep/golden_w<b>_t<T>.json (+ .preds.npy), results/board/sweep.json (+ preds),
         results/power/power_vivado.rpt
Outputs: results/sweep/summary.json, results/sweep/summary.md, report/figures/acc_vs_latency.png

Energy is an ESTIMATE: Vivado vectorless power x measured PL latency (same method as the paper,
which used Vivado power x simulated latency: 0.381 W x 0.52 ms = 0.198 mJ). No power meter used.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_SYN = 784 * 128 + 128 * 10
PAPER = dict(t_ms=0.52, power_w=0.381, energy_mj=0.198, nj_per_syn=1.95)


def vivado_power(rpt: Path) -> dict:
    s = rpt.read_text()
    g = lambda pat: float(re.search(pat, s).group(1))  # noqa: E731
    total = g(r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)")
    ps7 = g(r"\|\s*PS7\s*\|\s*([\d.]+)")
    ip = g(r"\|\s*snn_axi_0\s*\|\s*([\d.]+)")
    static = g(r"Device Static \(W\)\s*\|\s*([\d.]+)")
    return dict(total_w=total, ps7_w=ps7, pl_w=round(total - ps7, 3), snn_ip_w=ip, static_w=static)


def main():
    board = json.loads((ROOT / "results/board/sweep.json").read_text())
    pw = vivado_power(ROOT / "results/power/power_vivado.rpt")
    rows = []
    for p in board["points"]:
        b, t = p["wbits"], p["steps"]
        gj = json.loads((ROOT / f"results/sweep/golden_w{b}_t{t}.json").read_text())
        gp = np.load(ROOT / f"results/sweep/golden_w{b}_t{t}.preds.npy")[: p["n"]]
        hp = np.load(ROOT / f"results/board/sweep_preds_w{b}_t{t}.npy")
        r = dict(wbits=b, steps=t, golden_acc_10k=round(gj["golden_acc"], 2),
                 board_acc_1k=round(p["board_acc"], 2), agreement=round(100 * float((gp == hp).mean()), 2),
                 pl_cycles=p["pl_cycles"], model_cycles=gj["model_hw_cycles"],
                 pl_ms=round(p["pl_latency_ms"], 4), e2e_ms=round(p["e2e_latency_ms"], 3),
                 e_ip_uj=round(pw["snn_ip_w"] * p["pl_latency_ms"] * 1e3, 1),
                 e_pl_uj=round(pw["pl_w"] * p["pl_latency_ms"] * 1e3, 1))
        r["nj_per_syn_pl"] = round(r["e_pl_uj"] * 1e3 / N_SYN, 3)
        if "a9_sw_latency_ms" in p:
            r.update(a9_ms=round(p["a9_sw_latency_ms"], 1), speedup_pl=round(p["speedup_pl_vs_a9"]),
                     speedup_e2e=round(p["speedup_e2e_vs_a9"], 1))
        rows.append(r)

    out = ROOT / "results/sweep"
    (out / "summary.json").write_text(json.dumps(dict(power=pw, paper=PAPER, n_synapses=N_SYN,
                                                      board_timestamp=board["timestamp"],
                                                      bit_sha256=board["bit_sha256"], rows=rows), indent=2))

    md = ["| WBITS | T | golden acc 10k (%) | board acc 1k (%) | board=golden (%) | PL cycles (model) | PL ms | e2e ms | E_IP (uJ) | E_PL (uJ) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['wbits']} | {r['steps']} | {r['golden_acc_10k']:.2f} | {r['board_acc_1k']:.1f} | {r['agreement']:.0f} | "
                  f"{r['pl_cycles']} ({r['model_cycles']}) | {r['pl_ms']:.3f} | {r['e2e_ms']:.3f} | {r['e_ip_uj']} | {r['e_pl_uj']} |")
    md += ["", "| T | A9 event-driven ms | PL ms | e2e ms | speed-up PL | speed-up e2e |", "|---|---|---|---|---|---|"]
    for r in rows:
        if "a9_ms" in r:
            md.append(f"| {r['steps']} | {r['a9_ms']} | {r['pl_ms']:.3f} | {r['e2e_ms']:.3f} | {r['speedup_pl']}x | {r['speedup_e2e']}x |")
    t100 = next(r for r in rows if r["wbits"] == 8 and r["steps"] == 100)
    md += ["", f"Vivado power (vectorless estimate): total {pw['total_w']} W = PS7 {pw['ps7_w']} W + PL {pw['pl_w']} W "
               f"(of which snn_axi_0 {pw['snn_ip_w']} W, device static {pw['static_w']} W).",
           f"Paper point (Basys3, T/img {PAPER['t_ms']} ms, {PAPER['power_w']} W): {PAPER['energy_mj']} mJ/img, {PAPER['nj_per_syn']} nJ/syn.",
           f"Ours at W8/T=100 ({t100['pl_ms']} ms): PL {t100['e_pl_uj'] / 1e3:.4f} mJ/img ({t100['nj_per_syn_pl']} nJ/syn), "
           f"SNN IP only {t100['e_ip_uj'] / 1e3:.4f} mJ/img."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plot(rows, ROOT / "report/figures/acc_vs_latency.png")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    # categorical slots 1-4 (validated default palette), fixed order; W6 == W8 bit-for-bit -> merged
    series = [((8, 6), "W8 / W6", "#257de0", "o"), ((4,), "W4", "#f47230", "s"),
              ((3,), "W3", "#00b894", "^"), ((2,), "W2", "#f2a600", "D")]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for ax, show, ylim, title in ((axes[0], (0, 1, 2, 3), (0, 100), "(a) all weight widths"),
                                  (axes[1], (0, 1, 2), (92.5, 96.6), "(b) zoom, W>=3")):
        for k in show:
            bits, label, col, mk = series[k]
            pts = sorted((r["pl_ms"], r["golden_acc_10k"]) for r in rows if r["wbits"] == bits[0])
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=5, mec="white", mew=1, label=label, zorder=3)
            if ax is axes[1] or k == 3:
                ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", color=ink, fontsize=7.5)
        ax.set_xlim(0.08, 0.56); ax.set_ylim(*ylim)
        ax.set_xticks([0.115, 0.229, 0.458]); ax.set_xticklabels(["0.115\nT=25", "0.229\nT=50", "0.458\nT=100"])
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("PL latency per image (ms) @ 100 MHz"); ax.set_title(title, fontsize=8.5, color=ink, loc="left")
    axes[0].set_ylabel("MNIST test accuracy (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
