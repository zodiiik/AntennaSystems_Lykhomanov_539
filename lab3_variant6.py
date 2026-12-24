"""ЛР №3 — пірамідальний рупор, варіант 6 (Лихоманов А. М., 539).
Формули (3.41), (3.42), методика 3.7.1–3.7.2 посібника ХАІ.
Запуск: python lab3_variant6.py (потрібні numpy, scipy, matplotlib).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
import csv

LAMBDA = 0.03
A = B = 0.12
LEVEL = 1 / np.sqrt(2)
OUT = Path(__file__).resolve().parent / "results"

def factors(deg, plane):
    t = np.deg2rad(np.asarray(deg, dtype=float))
    u = (B if plane == "E" else A) / LAMBDA * np.sin(t)
    # E: sin(pi*u)/(pi*u). H: cos(pi*u)/(1-4*u^2).
    # The equivalent product of two sinc factors removes singularities at u=±0.5.
    if plane == "E":
        f = np.sinc(u)
    else:
        # cos(pi*u)/(1-4*u²)=pi/4*[sinc(u-0.5)+sinc(u+0.5)]
        f = np.pi / 4 * (np.sinc(u - .5) + np.sinc(u + .5))
    g = (1 + np.cos(t)) / 2
    return np.abs(f), g, np.abs(f * g)

def pattern(deg, plane):
    return factors(deg, plane)[2]

def nulls(plane):
    n = np.arange(1, 20)
    u = n if plane == "E" else n + 0.5
    ratio = (B if plane == "E" else A) / LAMBDA
    return np.degrees(np.arcsin(u[u <= ratio] / ratio))

def metrics(plane):
    z = nulls(plane)
    half = brentq(lambda x: pattern(x, plane) - LEVEL, 0, z[0])
    edges = sorted(set([*z, 90.0]))
    lobes = []
    for left, right in zip(edges, edges[1:]):
        if right-left < 1e-9:
            continue
        opt = minimize_scalar(lambda x: -pattern(x, plane), bounds=(left, right),
                              method="bounded", options={"xatol": 1e-11})
        x = opt.x if pattern(opt.x, plane) >= pattern(right,plane) else right
        value = float(pattern(x, plane))
        lobes.append((x, value, 20 * np.log10(value)))
    return half, z, lobes

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.grid": True, "grid.alpha": .3})
    th = np.linspace(0,90,1801)
    results = {p:metrics(p) for p in ("E","H")}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.8), sharex=True, constrained_layout=True)
    for ax, plane in zip(axes, ("E","H")):
        half, zeros, lobes = results[plane]
        primary, huygens, full = factors(th, plane)
        ax.plot(th,primary,"--",color="gray",lw=1.2,label="Основний множник")
        ax.plot(th,huygens,":",color="#696969", lw=1.2,label="Множник Гюйгенса")
        ax.plot(th,full,color="#123b72",lw=2,label=f"F{plane}(θ)")
        ax.axhline(LEVEL,color="#9a392b",ls="--",lw=1,label="0,7071")
        ax.vlines(half,0,LEVEL,color="#9a392b",ls=":")
        ax.scatter([half],[LEVEL],color="#9a392b",zorder=5)
        ax.scatter(zeros,np.zeros_like(zeros),marker="x",color="black",zorder=5,label="Нулі")
        ax.scatter([v[0] for v in lobes],[v[1] for v in lobes],marker="^",color="#206442",label="Бічні максимуми",zorder=5)
        ax.annotate(f"θ₀,₅ = {half:.2f}°\n2θ₀,₅ = {2*half:.2f}°",(half,LEVEL),xytext=(half+7,.82),
                    arrowprops={"arrowstyle":"->","lw":.8},fontsize=10)
        ax.set(title=f"Площина {plane}", ylabel="Нормована амплітуда",ylim=(-.03,1.06),xlim=(0,90))
        ax.set_xticks(np.arange(0,91,10))
        ax.legend(loc="upper right",fontsize=8,ncol=2)
    axes[1].set_xlabel("Кут θ, град")
    fig.savefig(OUT/"linear.png",dpi=190); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,5.1),subplot_kw={"projection":"polar"},constrained_layout=True)
    th2=np.linspace(-90,90,3601)
    for ax,p in zip(axes,("E","H")):
        half,zeros,lobes=results[p]
        ax.set_theta_zero_location("N");ax.set_theta_direction(-1)
        ax.set_thetamin(-90);ax.set_thetamax(90);ax.set_rlim(0,1.0)
        ax.set_rticks([.25,.5,LEVEL,1]);ax.set_yticklabels(["0,25","0,50","0,707","1"])
        ax.plot(np.deg2rad(th2),pattern(th2,p),color="#123b72",lw=2)
        ax.plot(np.deg2rad(th2),np.full_like(th2,LEVEL),"--",color="#9a392b",lw=1)
        for sign in (-1,1):
            ax.plot([sign*np.deg2rad(half)]*2,[0,LEVEL],":",color="#9a392b")
        ax.set_title(f"Площина {p}: 2θ₀,₅ = {2*half:.2f}°",pad=16)
    fig.savefig(OUT/"polar.png",dpi=190);plt.close(fig)
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["Plane","Half-power angle (deg)","HPBW (deg)","Nulls (deg)","Sidelobe angle (deg)","Amplitude","dB"])
        for p,(half,zeros,lobes) in results.items():
            for x,y,db in lobes:
                w.writerow([p,f"{half:.6f}",f"{2*half:.6f}",", ".join(f"{z:.6f}" for z in zeros),f"{x:.6f}",f"{y:.6f}",f"{db:.6f}"])
            print(p,"half:",half,"HPBW:",2*half,"nulls:",zeros,"lobes:",lobes)
    assert np.allclose(pattern([0], "E"),1) and np.allclose(pattern([0], "H"),1)
    assert np.allclose(pattern(nulls("E"),"E"),0,atol=1e-12)
    assert np.allclose(pattern(nulls("H"),"H"),0,atol=1e-12)
    assert np.isclose(factors(np.degrees(np.arcsin(.125)), "H")[0], np.pi/4)

if __name__ == "__main__":
    main()
