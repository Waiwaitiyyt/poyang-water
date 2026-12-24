import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from s1 import *
F=sorted((ROOT/"data/stack").glob("pilot_*.npz")); J=np.load(ROOT/"data/jrc.npz")
fig,ax=plt.subplots(2,6,figsize=(20,11))
for j,f in enumerate(F):
    z=np.load(f)
    for i,p in enumerate(("vv","vh")):
        a=10*np.log10(z[p][::4,::4]); ax[i,j].imshow(a,cmap="gray",vmin=(-24,-28)[i],vmax=(-3,-10)[i]); ax[i,j].set_title(f"{f.stem[6:]} {p}")
ax[0,5].imshow(np.where(J["occurrence"]==255,np.nan,J["occurrence"].astype(float))[::4,::4],cmap="Blues"); ax[0,5].set_title("JRC occurrence")
m=(J["extent"]==1)
for f,c in zip(F,plt.cm.viridis(np.linspace(0,.9,5))):
    z=np.load(f); ax[1,5].hist(10*np.log10(z["vh"][m]),bins=150,range=(-32,-5),histtype="step",color=c,label=f.stem[6:])
ax[1,5].legend(); ax[1,5].set_title("VH in JRC max extent")
for a in ax.flat[:11]:
    if a is not ax[1,5]: a.axis("off")
plt.tight_layout(); plt.savefig(ROOT/"data/quicklook.png",dpi=80)
