"""Method selection on the four pilot dates only."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as nd
from s1 import *; from s2 import PILOT
BAD=(0,1,3,8,9,10); S1=json.loads((ROOT/"data/s2_dates.json").read_text()); lake=np.load(ROOT/"data/lake.npz")["lake"]
def otsu(x,lo=-32,hi=0):
    h,e=np.histogram(x,512,(lo,hi)); c=(e[1:]+e[:-1])/2; h=h/h.sum(); w=h.cumsum(); m=(h*c).cumsum(); s=(m[-1]*w-m)**2/np.maximum(w*(1-w),1e-12); return c[s.argmax()]
def load(d):
    f=ROOT/f"data/stack/pilot_{d}.npz"; z=np.load(f); return [10*np.log10(nd.uniform_filter(z[p],3)) for p in("vv","vh")]
if __name__=="__main__":
    ring=nd.binary_dilation(lake,iterations=25); fig,ax=plt.subplots(4,6,figsize=(24,34)); V=slice(1300,2900,2),slice(300,2500,2)
    for i,d in enumerate(PILOT):
        z=np.load(ROOT/f"data/s2/{d}.npz"); g,n,s,c=[z[b].astype("f4") for b in("B03","B08","B11","SCL")]
        mn,nd_=(g-s)/(g+s),(g-n)/(g+n); ok=lake&np.isfinite(mn)&np.isfinite(nd_)&~np.isin(c,BAD); vv,vh=load(S1[d]["s1"])
        refs={"MNDWI>0":mn>0,"NDWI>0":nd_>0,"SCL6":c==6}
        print(f"\n{d} S1 {S1[d]['s1']} valid {ok.sum()/lake.sum():.3f}", {k:round(float(v[ok].mean()),3) for k,v in refs.items()}, "MNDWI/NDWI agree",round(float((refs['MNDWI>0']==refs['NDWI>0'])[ok].mean()),3))
        cand={}
        for nme,x in dict(VV=vv,VH=vh,SUM=(vv+vh)/2).items():
            t=otsu(x[ring]); cand[f"{nme} otsu {t:.1f}"]=x<t
        for t in(-20,-21,-22): cand[f"VH<{t}"]=vh<t
        for t in(-19.5,-18.5,-17.5): cand[f"SUM<{t}"]=(vv+vh)/2<t
        for k,m in cand.items(): print(f"  {k:18s}", {r:(round(float((m==v)[ok].mean()),3),round(float(m[ok].sum()/v[ok].sum()-1),3)) for r,v in refs.items()})
        rgb=np.dstack([s,n,g]); ax[i,0].imshow(np.clip(rgb[V]*3.5,0,1)); ax[i,0].set_title(d+" SWIR/NIR/G")
        for a,m,t in zip(ax[i,1:],(mn,nd_,vv,vh),("MNDWI","NDWI","VV","VH")): a.imshow(np.where(lake,m,np.nan)[V],cmap="RdBu" if "D" in t else "gray",vmin={"VV":-24,"VH":-28}.get(t,-.6),vmax={"VV":-5,"VH":-11}.get(t,.6)); a.set_title(t)
        x=(vv+vh)/2; m=x<otsu(x[ring]); w=refs["MNDWI>0"]; e=np.where(ok,m*1+w*2,-1)[V]; ax[i,5].imshow(e,cmap=matplotlib.colors.ListedColormap(["w","tan","red","orange","navy"]),vmin=-1,vmax=3); ax[i,5].set_title("red: radar only, orange: optical only")
    for a in ax.flat:a.axis("off")
    plt.tight_layout(); plt.savefig(ROOT/"data/choose.png",dpi=50)
