"""LR5, variant 6: waveguide slot antenna, textbook model (5.15), (5.26).
Run: python lab5_variant6.py --out results
Dependencies: numpy, scipy, matplotlib.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAM=2.5; A=2.3; N=6; SLOT=1.6; D=3.2
LC=2*A
LG=LAM/np.sqrt(1-(LAM/LC)**2)
K=2*np.pi/LAM
BETA=2*np.pi/LG
XI=BETA*D
S=LAM/LG
HP=1/np.sqrt(2)

def f_e(th):
    psi=K*D*np.sin(np.deg2rad(th))-XI
    return np.abs(np.mean(np.exp(1j*np.expand_dims(psi,-1)*np.arange(N)),axis=-1))

def f_h(th):
    theta=np.deg2rad(th)
    co=np.cos(theta)
    # continuous endpoint limit, zero on the slot axis
    return np.abs(np.divide(np.cos(np.pi/2*np.sin(theta)),co,
        out=np.zeros_like(co,dtype=float),where=np.abs(co)>1e-10))

def f_h_length(th):
    theta=np.deg2rad(th); co=np.cos(theta); alpha=np.pi*SLOT/LAM
    return np.abs(np.divide(np.cos(alpha*np.sin(theta))-np.cos(alpha),
        co*(1-np.cos(alpha)),out=np.zeros_like(co,dtype=float),where=np.abs(co)>1e-10))

def angle(s): return float(np.rad2deg(np.arcsin(s)))
ZEROS=[(m,angle(S+m*LAM/(D*N))) for m in range(-50,51)
       if m%N and -1<=S+m*LAM/(D*N)<=1]
MAINS=[(q,angle(S+q*LAM/D)) for q in range(-10,11)
       if -1<=S+q*LAM/D<=1]

def metrics():
    boundaries=[-90]+[t for m,t in ZEROS]+[90]
    peaks=[]
    for lo,hi in zip(boundaries,boundaries[1:]):
        res=minimize_scalar(lambda t:-float(f_e(t)),bounds=(lo,hi),method='bounded',
                            options={'xatol':1e-11})
        candidates=[(float(res.x),float(-res.fun)),(lo,float(f_e(lo))),(hi,float(f_e(hi)))]
        th,amp=max(candidates,key=lambda x:x[1])
        q=next((q for q,t in MAINS if lo<t<hi),None)
        if q is not None:
            th=next(t for i,t in MAINS if i==q); amp=1.
        peaks.append(dict(ang=th,amp=amp,db=20*np.log10(amp),q=q,lo=lo,hi=hi))
    beams=[]
    for p in peaks:
        if p['q'] is None:continue
        l=brentq(lambda x:float(f_e(x))-HP,p['lo'],p['ang'])
        r=brentq(lambda x:float(f_e(x))-HP,p['ang'],p['hi'])
        beams.append(dict(q=p['q'],ang=p['ang'],lo=l,hi=r,width=r-l,
                          null_l=p['lo'],null_r=p['hi'],nullwidth=p['hi']-p['lo']))
    h=brentq(lambda x:float(f_h(x))-HP,0,90)
    hlen=brentq(lambda x:float(f_h_length(x))-HP,0,90)
    return peaks,beams,h,hlen

def make_plots(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    peaks,beams,h,hlen=metrics()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    x=np.linspace(-90,90,36001); y=np.linspace(0,90,18001)
    for plane,t,func in [('E',x,f_e),('H',y,f_h)]:
        fig,ax=plt.subplots(figsize=(10,5.1),layout='constrained')
        ax.plot(t,func(t),color='#174f7b',lw=1.7,label='Нормована ДС')
        ax.axhline(HP,ls='--',color='#555',lw=1,label='0,7071')
        if plane=='E':
            ax.scatter([v for m,v in ZEROS],[0]*len(ZEROS),marker='x',color='#a11d1d',s=26,label='Нулі',zorder=4)
            side=[p for p in peaks if p['q'] is None]
            ax.scatter([p['ang'] for p in side],[p['amp'] for p in side],marker='^',color='#b36b00',s=27,label='Бічні/крайові максимуми',zorder=4)
            for b in beams:
                ax.scatter([b['ang']],[1],color='#127453',s=34,zorder=5)
                ax.annotate(f"q={b['q']}: {b['ang']:.2f}°",(b['ang'],1),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
                ax.hlines(HP,b['lo'],b['hi'],color='#127453',lw=3.0)
                ax.scatter([b['lo'],b['hi']],[HP,HP],s=15,color='#127453')
                ax.text((b['lo']+b['hi'])/2,HP-.085,f"{b['width']:.2f}°",ha='center',fontsize=9,color='#127453')
            ax.set_xlim(-90,90);ax.set_xticks(np.arange(-90,91,15))
        else:
            ax.scatter([90],[0],marker='x',color='#a11d1d',s=35,label='Нуль')
            ax.scatter([h],[HP],color='#127453')
            ax.hlines(HP,0,h,color='#127453',lw=2.8)
            ax.annotate(f"θ₀,₅ = {h:.2f}°\nΔθ = {2*h:.2f}°",(h,HP),xytext=(15,16),textcoords='offset points',fontsize=10,arrowprops={'arrowstyle':'->','color':'#127453'})
            ax.set_xlim(0,90);ax.set_xticks(np.arange(0,91,10))
        ax.set_ylim(-.025,1.13);ax.set_xlabel('θ, град');ax.set_ylabel('|F(θ)|')
        ax.set_title(f'Площина {plane}: лінійна діаграма');ax.grid(alpha=.25);ax.legend(loc='lower center',bbox_to_anchor=(.5,-.24),ncols=4,fontsize=9)
        fig.savefig(out/f'linear_{plane}.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.4,5.3),subplot_kw={'projection':'polar'},layout='constrained')
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
        ax.set_thetamin(-90 if plane=='E' else 0);ax.set_thetamax(90)
        ax.set_xticks(np.deg2rad(np.arange(-90 if plane=='E' else 0,91,15)))
        ax.plot(np.deg2rad(t),func(t),color='#174f7b',lw=2)
        ax.plot(np.deg2rad(t),np.full(t.shape,HP),'--',color='#555',lw=1)
        if plane=='E':
            # zero directions identifiable from dashed rays; origins coincide
            for m,v in ZEROS:ax.plot(np.deg2rad([v,v]),[0,.17],color='#a11d1d',lw=.8,alpha=.7)
            for p in peaks:
                ax.scatter(np.deg2rad(p['ang']),p['amp'],s=25,marker='o' if p['q'] is not None else '^',color='#127453' if p['q'] is not None else '#b36b00',zorder=5)
            for b in beams:
                ax.plot(np.deg2rad([b['lo'],b['hi']]),[HP,HP],color='#127453',lw=2,marker='o',ms=3)
        else:
            ax.scatter(np.deg2rad(h),HP,s=35,color='#127453')
            ax.plot(np.deg2rad([90,90]),[0,.17],color='#a11d1d',lw=1.3)
        ax.set_rlim(0,1.08);ax.set_rticks([.25,.5,.7071,1]);ax.set_yticklabels(['0,25','0,50','0,707','1,00']);ax.grid(alpha=.28)
        ax.set_title(f'Площина {plane}: полярна діаграма',pad=15)
        fig.savefig(out/f'polar_{plane}.png',dpi=180);plt.close(fig)
    with open(out/'lab5_variant6_results.csv','w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['theta_deg','E_normalized','H_normalized','H_length_corrected_reference'])
        for t in np.linspace(-90,90,1801):w.writerow([f'{t:.1f}',f'{float(f_e(t)):.8f}',f'{float(f_h(t)):.8f}',f'{float(f_h_length(t)):.8f}'])
    print('lambda_g=',LG,'k=',K,'beta=',BETA,'xi=',XI,'S=',S)
    print('zeros=',ZEROS)
    print('beams=',beams)
    print('peaks=',peaks)
    print('H half-angle=',h,'actual length sensitivity=',hlen)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results');args=p.parse_args()
    make_plots(args.out)
