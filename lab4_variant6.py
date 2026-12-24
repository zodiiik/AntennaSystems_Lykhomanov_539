"""ЛР № 4 — діелектрична стрижнева антена, варіант 6.
Розрахунок за посібником ХАІ: формули (4.2)–(4.5), (4.16)–(4.17),
підрозділи 4.5–4.6. Фазову швидкість оцінено за рис. 4.7.
Запуск: python lab4_variant6.py (numpy, scipy, matplotlib).
"""
from pathlib import Path
import csv
import numpy as np
from scipy.special import j1
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

LAM, H, L, D = 3.7, 15., 23.7, 2.3  # cm
EPS = 2.2
V_REL = 0.85  # графічна інтерполяція між eps=2 та 2.5 при d/(2*lambda)=0.311
XI = 1/V_REL
XI_OPT = 1 + LAM/(2*L)  # формула (4.7), ідеальний коефіцієнт для заданої довжини
LEVEL = 1/np.sqrt(2)
OUT = Path(__file__).resolve().parent/"results"

def factors(deg, xi=XI):
    t = np.deg2rad(np.asarray(deg, dtype=float))
    u = L/LAM*(xi-np.cos(t))
    u0 = L/LAM*(xi-1)
    fb = np.sinc(u)/np.sinc(u0)  # відносно осьового значення
    x = np.pi*D/LAM*np.sin(t)
    elem = np.ones_like(x)
    np.divide(2*j1(x),x,out=elem,where=np.abs(x)>1e-12)
    arr = np.cos(np.pi*H/LAM*np.sin(t))
    return fb,elem,np.cos(t),arr

def raw(deg, rods, plane, xi=XI):
    fb,elem,c,arr = factors(deg,xi)
    return np.abs(fb*elem*(c if plane=="E" else 1)*(arr if rods==2 else 1))

def nulls(rods, plane, xi=XI):
    m = np.arange(1,int(np.ceil(xi*L/LAM))+1)
    arg = xi-m*LAM/L
    z = list(np.degrees(np.arccos(arg[(arg>=0)&(arg<1)])))
    if rods==2:
        q = (np.arange(0,100)+.5)*LAM/H
        z.extend(np.degrees(np.arcsin(q[q<=1])))
    if plane=="E": z.append(90.)
    return np.array(sorted(set(z)))

def metrics(rods,plane,xi=XI):
    theta=np.linspace(0,90,18001)
    f=raw(theta,rods,plane,xi)
    idx,_=find_peaks(f)
    candidates=[]
    if f[0]>=f[1]:candidates.append((0.,float(f[0])))
    for i in idx:
        opt=minimize_scalar(lambda x:-raw(x,rods,plane,xi),
                            bounds=(theta[i-1],theta[i+1]),method="bounded")
        candidates.append((float(opt.x),float(-opt.fun)))
    if f[-1]>=f[-2]:candidates.append((90.,float(f[-1])))
    peak,scale=max(candidates,key=lambda x:x[1])
    norm=lambda x:raw(x,rods,plane,xi)/scale
    v=f/scale
    crossings=np.flatnonzero((v[1:]-LEVEL)*(v[:-1]-LEVEL)<0)
    roots=[brentq(lambda x:norm(x)-LEVEL,theta[i],theta[i+1]) for i in crossings]
    lo=max([x for x in roots if x<peak],default=0.)
    hi=min([x for x in roots if x>peak],default=90.)
    width=hi-lo if peak>0 else 2*hi
    lobes=[(x,y/scale,20*np.log10(y/scale)) for x,y in candidates
           if abs(x-peak)>1e-5 and y>1e-12]
    return dict(peak=peak,scale=scale,axis=float(norm(0)),lo=lo,hi=hi,width=width,
                zeros=nulls(rods,plane,xi),lobes=lobes)

def main():
    OUT.mkdir(exist_ok=True)
    cases=[(1,"E"),(1,"H"),(2,"E"),(2,"H")]
    M={case:metrics(*case) for case in cases}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.grid":True,"grid.alpha":.28})
    t=np.linspace(0,90,4501)
    for rods in (1,2):
        fig,axs=plt.subplots(2,1,figsize=(10,7.7),sharex=True,constrained_layout=True)
        for a,plane in zip(axs,("E","H")):
            q=M[rods,plane]; F=lambda x:raw(x,rods,plane)/q["scale"]
            a.plot(t,F(t),lw=2,color="#1c4679",label=f"F{plane}(θ)")
            a.axhline(LEVEL,ls="--",color="#a33d32",label="0,7071")
            a.scatter(q["zeros"],np.zeros_like(q["zeros"]),marker="x",color="black",zorder=5,label="Нулі")
            a.scatter([v[0] for v in q["lobes"]],[v[1] for v in q["lobes"]],marker="^",color="#197651",label="Інші максимуми",zorder=5)
            a.scatter([q["peak"]],[1],color="#a33d32",marker="o",s=24,zorder=5)
            a.vlines([q["lo"],q["hi"]],0,LEVEL,linestyles=":",color="#a33d32")
            a.annotate(f'Δθ = {q["width"]:.2f}°',(q["hi"],LEVEL),
                       xytext=(q["hi"]+8,.84),arrowprops={"arrowstyle":"->","lw":.7})
            a.set(title=f"{rods} стриж. — площина {plane}",ylabel="Нормована амплітуда",xlim=(0,90),ylim=(-.04,1.06))
            a.set_xticks(np.arange(0,91,10));a.legend(loc="upper right",fontsize=8,ncol=2)
        axs[-1].set_xlabel("Кут θ, град")
        fig.savefig(OUT/f"linear_{rods}.png",dpi=190);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(10,5),subplot_kw={"projection":"polar"},constrained_layout=True)
        tt=np.linspace(-90,90,9001)
        for a,plane in zip(axs,("E","H")):
            q=M[rods,plane]
            a.set_theta_zero_location("N");a.set_theta_direction(-1)
            a.set_thetamin(-90);a.set_thetamax(90);a.set_rlim(0,1.02)
            a.set_rticks([.25,.5,LEVEL,1]);a.set_yticklabels(["0,25","0,50","0,707","1"])
            a.plot(np.deg2rad(tt),raw(tt,rods,plane)/q["scale"],color="#1c4679",lw=1.8)
            a.plot(np.deg2rad(tt),np.full_like(tt,LEVEL),ls="--",color="#a33d32",lw=1)
            for s in (-1,1):
                for x in (q["lo"],q["hi"]):a.plot([s*np.deg2rad(x)]*2,[0,LEVEL],":",color="#a33d32",lw=.9)
            a.set_title(f"{plane}: Δθ = {q['width']:.2f}°",pad=14)
        fig.savefig(OUT/f"polar_{rods}.png",dpi=190);plt.close(fig)
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["Rods","Plane","Main peak deg","Axial normalized","Half-power lower deg","Half-power upper deg","HPBW deg","Nulls deg","Side maximum deg","Amplitude","Level dB"])
        for (rods,plane),q in M.items():
            for x,y,db in q["lobes"]:
                w.writerow([rods,plane,*[f"{q[k]:.6f}" for k in ("peak","axis","lo","hi","width")],
                           "; ".join(f"{z:.6f}" for z in q["zeros"]),f"{x:.6f}",f"{y:.6f}",f"{db:.6f}"])
            assert np.allclose(raw(q["zeros"],rods,plane),0,atol=1e-12)
            assert abs(raw(q["peak"],rods,plane)/q["scale"]-1)<1e-10
            print(rods,plane,q)
    print("XI",XI,"XI_OPT",XI_OPT)

if __name__=="__main__":
    main()
