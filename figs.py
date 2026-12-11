import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from planner import Show, N
R=json.load(open('results.json'))
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
BLUE="#2a6fdb"; GREY="#8a8f98"; DARK="#333740"
ms=Show("minsnap")
# ---------- Fig 2: formations (small multiples) ----------
forms=ms.formations
fig=plt.figure(figsize=(11,5.2))
for k,(name,F) in enumerate(forms[1:9]):
    ax=fig.add_subplot(2,4,k+1,projection='3d')
    t0 = [t for t,n in ms.labels if n==name][0]
    ts=np.linspace(0,ms.T,600); P,_,_=ms.sample(ts)
    for i in range(N): ax.plot(P[:,i,0],P[:,i,1],P[:,i,2],color=GREY,lw=0.4,alpha=0.5)
    ax.scatter(F[:,0],F[:,1],F[:,2],color=BLUE,s=28,depthshade=False)
    ax.set_title(f"{k+1}. {name}\n(t = {t0:.1f} s)",fontsize=9)
    ax.set_xlim(-1.4,1.4);ax.set_ylim(-1.2,1.2);ax.set_zlim(0,2.1)
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_zticks([0,1,2])
    ax.tick_params(labelsize=7,pad=0); ax.view_init(22,-60)
fig.suptitle("Designed show: eight keyframe formations joined by minimum-snap transitions (33 s, d = 0.6 m)",fontsize=11,x=0.02,ha='left')
fig.tight_layout(); fig.savefig("fig/fig2_show.png",dpi=200); plt.close()

# ---------- Fig 3: tracking over time (one run) ----------
r=np.load("rec_nominal.npz"); l=np.load("rec_linear.npz")
t=r['t']; e=np.linalg.norm(r['p']-r['pref'][:,None],axis=-1)[:,0]  # run 0, all drones
el=np.linalg.norm(l['p']-l['pref'][:,None],axis=-1)[:,0]
fig,ax=plt.subplots(2,1,figsize=(9,5),sharex=True,gridspec_kw={"height_ratios":[1.2,1]})
for i in range(N):
    ax[0].plot(t,r['pref'][:,i,2],color=GREY,lw=1,ls='--')
    ax[0].plot(t,r['p'][:,0,i,2],color=BLUE if i==0 else DARK,lw=0.9,alpha=0.9 if i==0 else 0.35)
ax[0].set_ylabel("height z [m]"); ax[0].set_title("Simulated heights follow the reference (dashed); drone 1 highlighted",loc='left',fontsize=10)
ax[1].plot(t,el.mean(1)*100,color=GREY,lw=1,label="linear keyframes (C0)")
ax[1].plot(t,e.mean(1)*100,color=BLUE,lw=1.2,label="minimum-snap (C4)")
ax[1].set_ylabel("mean 3D error [cm]"); ax[1].set_xlabel("show time [s]"); ax[1].legend(frameon=False,loc='upper right')
for tt,n in ms.labels[1:-1]:
    for a in ax: a.axvline(tt,color='#d0d3d8',lw=0.6,zorder=0)
fig.tight_layout(); fig.savefig("fig/fig3_tracking.png",dpi=200); plt.close()

# ---------- Fig 4: latency x noise heatmap ----------
s=R['sweep_comp0']; G=np.array(s['rmse'])*100
fig,ax=plt.subplots(figsize=(6.4,4.2))
im=ax.imshow(G,cmap="Blues",origin='lower',vmin=3,vmax=8.5,aspect='auto')
ax.set_xticks(range(5),[f"{x*100:g}" for x in s['sig']]); ax.set_yticks(range(5),[f"{x*1000:g}" for x in s['lat']])
ax.set_xlabel("camera noise σ per axis [cm]"); ax.set_ylabel("end-to-end latency [ms]")
for a in range(5):
    for b in range(5):
        ax.text(b,a,f"{G[a,b]:.1f}",ha='center',va='center',fontsize=9,color='white' if G[a,b]>6.3 else DARK)
ax.add_patch(plt.Rectangle((1.5,0.5),1,1,fill=False,ec='#d9480f',lw=2))
ax.set_title("Tracking RMSE [cm] stays ≤ 5.2 cm up to 80 ms and σ = 2 cm",loc='left',fontsize=10)
cb=fig.colorbar(im,ax=ax,fraction=0.04); cb.set_label("RMSE [cm]")
fig.tight_layout(); fig.savefig("fig/fig4_sweep.png",dpi=200); plt.close()

# ---------- Fig 5: desync fault ----------
E=R['E4_desync']; dls=[0.25,0.5,0.75,1.0]
fig,ax=plt.subplots(figsize=(6.6,4.0))
for sf,col,lab,off in [(0,GREY,"reference tracking only",-0.012),(1,BLUE,"with reactive separation layer",0.012)]:
    m=[E[f"{d}_{sf}"]['mean'] for d in dls]; lo=[E[f"{d}_{sf}"]['min'] for d in dls]
    x=np.array(dls)+off
    ax.errorbar(x,m,yerr=[np.array(m)-np.array(lo),np.zeros(4)],fmt='o',color=col,capsize=3,lw=1.4,label=lab)
ax.axhline(0.30,color=DARK,lw=0.8,ls='--'); ax.text(1.03,0.30,"0.30 m safety\nmargin",va='center',fontsize=8)
ax.axhline(0.10,color='#c92a2a',lw=0.8,ls=':'); ax.text(1.03,0.10,"≈ contact\n(0.10 m)",va='center',fontsize=8,color='#c92a2a')
ax.set_xlim(0.15,1.2); ax.set_ylim(0,0.48)
ax.set_xlabel("one drone runs late by [s]"); ax.set_ylabel("minimum separation [m]")
ax.set_xticks(dls)
ax.set_title("A 1 s desynchronisation drives the closest pair to 0.09 m; the layer keeps ≥ 0.22 m",loc='left',fontsize=9.5)
ax.legend(frameon=False,loc='lower left',fontsize=8.5)
fig.tight_layout(); fig.savefig("fig/fig5_desync.png",dpi=200); plt.close()
print("ok")
