"""ЛР №2. Дослідження директорної антени. Варіант 6 (520 МГц, N=11).
Розрахунок за методикою Тоцького і Науменка, частина 1, § 1.3–1.4.
Запуск: python lab2_variant6.py
Залежності: numpy, scipy, matplotlib.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import matplotlib.pyplot as plt

F_MHZ = 520
N = 11
C = 3e8
LAMBDA = C / (F_MHZ * 1e6)
D = LAMBDA / 4  # приблизно чверть хвилі, як у методичці, § 1.2
K = 2 * np.pi / LAMBDA
L = (N - 1) * D
LEVEL = 1 / np.sqrt(2)
OUT = Path(__file__).resolve().parent / "lab2_results"


def array_factor(deg):
    theta = np.deg2rad(deg)
    x = K * D * (1 - np.cos(theta)) / 2
    return np.sinc(N * x / np.pi) / np.sinc(x / np.pi)


def element_e(deg):
    theta = np.deg2rad(deg)
    cos_theta = np.cos(theta)
    return np.divide(np.cos(np.pi / 2 * np.sin(theta)), cos_theta,
                     out=np.zeros_like(cos_theta), where=np.abs(cos_theta) > 1e-10)


def pattern_h(deg):
    return np.abs(array_factor(deg))


def pattern_e(deg):
    return np.abs(element_e(deg) * array_factor(deg))


def db(value):
    return 20 * np.log10(value) if value > 0 else float("-inf")


def analyze():
    m = np.arange(1, int(np.floor(N * D / LAMBDA)) + 1)
    zeros = list(np.rad2deg(np.arccos(1 - m * LAMBDA / (N * D))))
    approx = []
    for n in range(1, N):
        arg = 1 - (2 * n + 1) * LAMBDA / (2 * N * D)
        if not 0 <= arg <= 1:
            break
        angle = float(np.rad2deg(np.arccos(arg)))
        h = abs(1 / (N * np.sin(np.pi * (2 * n + 1) / (2 * N))))
        approx.append((n, angle, h, float(element_e(angle) * h)))
    results = {}
    for label, function in (("H", pattern_h), ("E", pattern_e)):
        half = brentq(lambda t: float(function(t)) - LEVEL, 0, zeros[0])
        lobes = []
        for i, (a, b) in enumerate(zip(zeros, zeros[1:] + [90.0]), start=1):
            optimum = minimize_scalar(lambda t: -float(function(t)),
                                      method="bounded", bounds=(a, b),
                                      options={"xatol": 1e-10})
            angle = max((a, float(optimum.x), b), key=lambda t: float(function(t)))
            value = float(function(angle))
            lobes.append((i, angle, value, db(value)))
        results[label] = {"half": half, "width": 2 * half,
                          "zeros": zeros + ([90.0] if label == "E" else []),
                          "lobes": lobes, "at90": float(function(90))}
    return results, approx


def save_csv(results):
    with (OUT / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["plane", "parameter", "angle_deg", "amplitude", "level_db"])
        for plane, r in results.items():
            writer.writerow([plane, "half_power", f"{r['half']:.6f}", f"{LEVEL:.6f}", f"{db(LEVEL):.6f}"])
            writer.writerow([plane, "HPBW", f"{r['width']:.6f}", "", ""])
            for z in r["zeros"]:
                writer.writerow([plane, "null", f"{z:.6f}", 0, "-inf"])
            for i, t, v, level in r["lobes"]:
                writer.writerow([plane, f"sidelobe_{i}", f"{t:.6f}", f"{v:.6f}", f"{level:.6f}"])


def plot(results):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    configs = (("H", pattern_h, "#154d8a"), ("E", pattern_e, "#b04728"))
    theta = np.linspace(0, 90, 1801)
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True, constrained_layout=True)
    for ax, (label, func, color) in zip(axes, configs):
        r = results[label]
        ax.plot(theta, func(theta), color=color, lw=2, label=f"F_{label}(θ)")
        ax.axhline(LEVEL, color="0.35", ls="--", lw=1, label="0,7071")
        ax.axvline(r["half"], color="0.35", ls=":", lw=1)
        ax.scatter([r["half"]], [LEVEL], color=color, zorder=5)
        ax.annotate(f"θ₀,₅ = {r['half']:.2f}°\n2θ₀,₅ = {r['width']:.2f}°",
                    (r["half"], LEVEL), xytext=(r["half"]+6, .85),
                    arrowprops={"arrowstyle": "-", "color": "0.35"}, fontsize=9)
        ax.scatter(r["zeros"], np.zeros(len(r["zeros"])), marker="x", color="black",
                   zorder=6, label="Нулі")
        for z in r["zeros"]:
            ax.annotate(f"{z:.2f}°", (z, 0), xytext=(0, 5), textcoords="offset points",
                        ha="right" if z > 87 else "center", fontsize=8)
        ax.scatter([x[1] for x in r["lobes"]], [x[2] for x in r["lobes"]],
                   marker="^", color=color, zorder=6, label="Бічні максимуми")
        for i, t, v, level in r["lobes"]:
            ax.annotate(f"{t:.2f}°; {v:.3f}", (t, v),
                        xytext=(0, 14 if i == 1 else 25), textcoords="offset points",
                        ha="right" if t > 80 else "center", fontsize=8,
                        arrowprops={"arrowstyle": "-", "color": color, "lw": .7})
        ax.set(xlim=(0, 90), ylim=(-.055, 1.05), ylabel="F(θ)", title=f"Площина {label}")
        ax.set_xticks(np.arange(0, 91, 10))
        ax.grid(alpha=.22)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    axes[-1].set_xlabel("Кут θ, градуси")
    fig.suptitle("Нормовані діаграми спрямованості — 520 МГц, N = 11", fontsize=13)
    fig.savefig(OUT / "linear.png", dpi=180)
    plt.close(fig)

    symmetry_theta = np.linspace(-90, 90, 3601)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0), subplot_kw={"projection": "polar"},
                             constrained_layout=True)
    for ax, (label, func, color) in zip(axes, configs):
        r = results[label]
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_thetagrids(np.arange(-90, 91, 30))
        ax.set_ylim(0, 1.03)
        ax.set_rticks([.25, .5, .7071, 1])
        ax.set_yticklabels(["0,25", "0,50", "0,707", "1"])
        ax.plot(np.deg2rad(symmetry_theta), func(symmetry_theta), color=color, lw=2.2)
        ax.plot(np.deg2rad(symmetry_theta), np.full_like(symmetry_theta, LEVEL),
                ls="--", color="0.5", lw=.9)
        for sign in (-1, 1):
            ax.scatter(np.deg2rad(sign * r["half"]), LEVEL, s=24, color=color, zorder=6)
            for z in r["zeros"]:
                ax.plot([np.deg2rad(sign*z)]*2, [0, .20], ls=":", color="black", lw=1)
            for _, t, v, _ in r["lobes"]:
                ax.scatter(np.deg2rad(sign*t), v, marker="^", color=color, s=25, zorder=7)
        ax.set_title(f"Площина {label}\nШирина: {r['width']:.2f}°", pad=14)
        ax.grid(alpha=.3)
    fig.suptitle("Полярні діаграми — передня напівплощина (−90°…90°)", fontsize=13)
    fig.savefig(OUT / "polar.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    results, approx = analyze()
    print(f"Варіант 6: f = {F_MHZ} МГц; N = {N}")
    print(f"λ = {LAMBDA:.6f} м; d = {D:.6f} м; L = {L:.6f} м; k = {K:.6f} рад/м")
    print("Оцінка максимумів за формулами (1.21), (1.23):", approx)
    for plane, r in results.items():
        print(f"{plane}: θ₀,₅={r['half']:.4f}°, HPBW={r['width']:.4f}°, F(90°)={r['at90']:.6f}")
        print("Нулі:", r["zeros"])
        print("Бічні пелюстки (№, кут, амплітуда, дБ):", r["lobes"])
    save_csv(results)
    plot(results)


if __name__ == "__main__":
    main()
