"""LR7: parabolic reflector antenna, variant 6. Equations (7.16)-(7.17).
Run: python lab7_variant6.py --out results
Dependencies: numpy, scipy, matplotlib.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from scipy.special import jv,jvp
from scipy.optimize import brentq,minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAM=.025; D=.5; FOCAL=.25
K=2*np.pi/LAM; R=D/2; P=2*FOCAL
V=3.5*R/P; W=1.5*V
C0=.74*jv(1,V)/V+.13
HP=1/np.sqrt(2)
A_LIM=.5*(jv(0,V)**2+jv(1,V)**2)
C_LIM=.5*(jv(1,W)*jvp(2,W)-jv(0,W)*jv(2,W))
def components(u):
    u=np.asarray(u,dtype=float)
    denA=V**2-u*u; denC=W**2-u*u
    a=np.divide(V*jv(1,V)*jv(0,u)-u*jv(1,u)*jv(0,V),denA,
                out=np.full_like(u,A_LIM),where=np.abs(denA)>1e-8)
    b=np.divide(jv(1,u),u,out=np.full_like(u,.5),where=np.abs(u)>1e-10)
    c=np.divide(u*jv(1,u)*jv(2,W)-W*jv(1,W)*jv(2,u),denC,
                out=np.full_like(u,C_LIM),where=np.abs(denC)>1e-8)
    return a,b,c
def signed(th,plane):
    t=np.deg2rad(th);u=K*R*np.sin(t)
    a,b,c=components(u)
    return np.cos(t/2)**2*(.74*a+.26*b+(.25 if plane=='E' else -.25)*c)/C0
def amp(th,plane):return np.abs(signed(th,plane))
def metrics(plane):
    th=np.linspace(0,90,18001)
    y=signed(th,plane)
    zeros=[]
    for i in np.flatnonzero(y[:-1]*y[1:]<0):
        zeros.append(brentq(lambda t:float(signed(t,plane)),th[i],th[i+1],xtol=1e-12))
    # Using signed function avoids missing a zero of its absolute value
    h=brentq(lambda t:float(amp(t,plane))-HP,0,zeros[0],xtol=1e-12)
    lobes=[]
    for l,r in zip(zeros,zeros[1:]+[90.]):
        opt=minimize_scalar(lambda t:-float(amp(t,plane)),bounds=(l,r),method='bounded',options={'xatol':1e-11})
        candidates=[(float(opt.x),float(-opt.fun)),(r,float(amp(r,plane)))]
        ang,val=max(candidates,key=lambda p:p[1])
        lobes.append((ang,val,20*np.log10(val),abs(ang-90)<1e-7))
    return {'zeros':zeros,'lobes':lobes,'half':h,'width':2*h}
def make_plots(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    th=np.linspace(0,90,18001)
    for plane in ('E','H'):
        m=metrics(plane);h=m['half'];z=m['zeros'];lob=m['lobes']
        y=amp(th,plane)
        fig,axes=plt.subplots(2,1,figsize=(10,6.25),layout='constrained',height_ratios=[1,1])
        for ax,xlim in zip(axes,[(0,90),(0,20)]):
            ax.plot(th,y,color='#174f7b',lw=1.6,label='Нормована ДС')
            ax.axhline(HP,color='#666',ls='--',lw=1,label='0,7071')
            ax.scatter(z,np.zeros(len(z)),marker='x',s=20,color='#a12e2e',label='Нулі',zorder=4)
            ax.scatter([p[0] for p in lob],[p[1] for p in lob],marker='^',s=23,color='#a26400',label='Бічні максимуми',zorder=5)
            ax.scatter([h],[HP],color='#127453',zorder=5)
            ax.plot([0,h],[HP,HP],color='#127453',lw=2)
            ax.set_xlim(*xlim);ax.set_ylim(-.02,1.05);ax.set_ylabel('|F(θ)|');ax.grid(alpha=.25)
        axes[0].set_xticks(np.arange(0,91,10));axes[0].set_title(f'Площина {plane}: весь перший квадрант')
        axes[1].set_xticks(np.arange(0,21,2));axes[1].set_title('Збільшення області головної та перших бічних пелюсток')
        axes[1].set_xlabel('θ, град')
        axes[1].annotate(f'θ₀,₅ = {h:.3f}°\nΔθ = {2*h:.3f}°',(h,HP),xytext=(5,.72),textcoords='data',arrowprops={'arrowstyle':'->','color':'#127453'})
        axes[0].legend(loc='upper right',ncol=2,fontsize=8)
        fig.savefig(out/f'linear_{plane}.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4.9),subplot_kw={'projection':'polar'},layout='constrained')
        for ax,tmax,lim,title in zip(axes,[90,20],[1.05,1.05],['Весь перший квадрант','Збільшення головної пелюстки']):
            ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
            ax.set_thetamin(0);ax.set_thetamax(tmax)
            ax.plot(np.deg2rad(th),y,color='#174f7b',lw=1.7)
            ax.plot(np.deg2rad(th),np.full(th.shape,HP),color='#666',ls='--',lw=1)
            ax.scatter(np.deg2rad([p[0] for p in lob if p[0]<=tmax]),[p[1] for p in lob if p[0]<=tmax],marker='^',s=22,color='#a26400',zorder=5)
            for t in z:
                if t<=tmax:ax.plot(np.deg2rad([t,t]),[0,.12],color='#a12e2e',lw=.85,alpha=.75)
            ax.scatter(np.deg2rad(h),HP,marker='o',s=26,color='#127453',zorder=5)
            ax.set_rlim(0,lim);ax.set_rticks([.25,.5,HP,1]);ax.set_yticklabels(['0,25','0,50','0,707','1,00']);ax.grid(alpha=.25)
            ax.set_xticks(np.deg2rad(np.arange(0,tmax+1,15 if tmax==90 else 5)))
            ax.set_title(title,pad=14,fontsize=10)
        fig.suptitle(f'Площина {plane}: полярні діаграми')
        fig.savefig(out/f'polar_{plane}.png',dpi=180);plt.close(fig)
    with open(out/'lab7_variant6_results.csv','w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f);wr.writerow(['theta_deg','u','E_normalized','H_normalized'])
        for t in np.linspace(0,90,9001): wr.writerow([f'{t:.2f}',f'{K*R*np.sin(np.deg2rad(t)):.8f}',f'{float(amp(t,"E")):.10f}',f'{float(amp(t,"H")):.10f}'])
    print('k,R,p,v,w,C0',K,R,P,V,W,C0)
    for pl in ('E','H'):print(pl,metrics(pl))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results');args=p.parse_args();make_plots(args.out)
