#!/usr/bin/env python3
"""Supplementary Figure 5 V2 — DESCRIPTIVE homeolog-resolved EXPRESSION structure only.
Single claim: homeolog-resolved expression structure accompanies the frog limb developmental-
competence contrast. No necessity / causality / subfunctionalization / subgenome-dominance / transfer.
All axes say 'equal-library expression effect', never 'competence effect'. Recomputed from H5AD."""
from __future__ import annotations
import json, hashlib, os
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

PACKAGE=Path(__file__).resolve().parents[3]
ROOT=Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
HERE=PACKAGE/"analysis/homeolog"
SD=HERE/"results"; FIG=PACKAGE/"figures/supplementary"
for f in sorted(Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf")):
    font_manager.fontManager.addfont(str(f))
INK="#173042"; TEXT="#304550"; MUTED="#718089"; LINE="#D6E0E4"; GRID="#E8EEF0"
BLUE="#357DA3"; TEAL="#158D85"; GOLD="#D3A038"; CORAL="#CE675E"; NAVY="#173042"
DENS=LinearSegmentedColormap.from_list("dens",["#EAF1F6","#9DC3D8","#357DA3","#173042"])

def journal_style():
    plt.rcParams.update({"font.family":"Arimo","font.size":8.2,"axes.titlesize":9.4,
        "axes.titleweight":"bold","axes.labelsize":8.1,"axes.labelcolor":TEXT,"axes.edgecolor":"#AEBBC2",
        "axes.linewidth":0.8,"xtick.labelsize":7.1,"ytick.labelsize":7.1,"xtick.color":TEXT,
        "ytick.color":TEXT,"legend.fontsize":6.9,"pdf.fonttype":42,"ps.fonttype":42,
        "svg.fonttype":"path","savefig.dpi":360})
def clean(ax,ygrid=False,xgrid=False):
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#AEBBC2"); ax.spines["bottom"].set_color("#AEBBC2"); ax.grid(False)
    if ygrid: ax.grid(axis="y",color=GRID,lw=0.7,zorder=0)
    if xgrid: ax.grid(axis="x",color=GRID,lw=0.7,zorder=0)

# ---------------- recompute pair-level effects (equal-library) ----------------
a=ad.read_h5ad(ROOT/"data/processed/limb_tp63_epidermis_counts.h5ad")
X=a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
sz=X.sum(1,keepdims=True); sz[sz==0]=1; Ln=np.log1p(X/sz*1e4)
obs=a.obs; B=(obs.condition=="B").values; st=obs["stage"].values.astype(float); lib=obs["sample"].astype(str).values
s52=sorted(set(lib[B&(st==52)])); s58=sorted(set(lib[B&(st==58)])); assert len(s52)==3 and len(s58)==2
def libmeans(Ls): return np.vstack([Ln[B&(lib==L)].mean(0) for L in Ls])
def eff_from(l52,l58): return libmeans(l52).mean(0)-libmeans(l58).mean(0)
eff=eff_from(s52,s58); expr=Ln[B].mean(0)
vn=pd.Series(a.var_names.astype(str)); suf=vn.str.extract(r"\.([LS])$",expand=False); base=vn.str.replace(r"\.[LS]$","",regex=True)
thr=np.quantile(np.abs(eff),0.9)
D=pd.DataFrame({"gene":vn.values,"base":base.values,"suf":suf.values,"eff":eff,"expr":expr})
L=D[D.suf=="L"].set_index("base"); S=D[D.suf=="S"].set_index("base"); common=sorted(set(L.index)&set(S.index))
P=pd.DataFrame({"base_gene":common,"effect_L":L.loc[common,"eff"].values,"effect_S":S.loc[common,"eff"].values,
    "expression_L":L.loc[common,"expr"].values,"expression_S":S.loc[common,"expr"].values})
P["same_direction"]=np.sign(P.effect_L)==np.sign(P.effect_S)
P["abs_effect_L"]=P.effect_L.abs(); P["abs_effect_S"]=P.effect_S.abs()
P["high_effect_pair"]=(P.abs_effect_L>thr)|(P.abs_effect_S>thr)
P["low_expression_L"]=P.expression_L<=0.1; P["low_expression_S"]=P.expression_S<=0.1
# central display window = shared 99th pct of pooled abs effects
climit=float(np.quantile(np.r_[P.abs_effect_L,P.abs_effect_S],0.99))
P["shown_in_central_panel_a"]=(P.abs_effect_L<=climit)&(P.abs_effect_S<=climit)
n_shown=int(P.shown_in_central_panel_a.sum()); n_out=len(P)-n_shown; pct_shown=100*n_shown/len(P)
P=P.round(6)

# ---------------- aggregate stats ----------------
rho=spearmanr(P.effect_L,P.effect_S)[0]; rng=np.random.default_rng(0); Bn=10000
exceed=sum(spearmanr(P.effect_L,rng.permutation(P.effect_S.values))[0]>=rho for _ in range(Bn))
lolo=[]
for drop in s52+s58:
    k52=[x for x in s52 if x!=drop]; k58=[x for x in s58 if x!=drop]; e=eff_from(k52,k58)
    Ld=pd.Series(e[(suf=="L").values],index=base[suf=="L"].values); Sd=pd.Series(e[(suf=="S").values],index=base[suf=="S"].values)
    lolo.append(round(float(spearmanr(Ld.loc[P.base_gene].values,Sd.loc[P.base_gene].values)[0]),3))
sd_all=float(P.same_direction.mean()); hi=P[P.high_effect_pair]; sd_hi=float(hi.same_direction.mean())
ok=(P.expression_L>0.1)&(P.expression_S>0.1); wp=float(wilcoxon(P.abs_effect_L[ok],P.abs_effect_S[ok]).pvalue)
agg=pd.DataFrame([("spearman_rho_full",round(float(rho),3)),("permutation_B",Bn),("permutation_exceedance",exceed),
 ("permutation_p_plus_one","<1e-4" if exceed==0 else round((exceed+1)/(Bn+1),5)),
 ("lolo_rho_values","; ".join(map(str,lolo))),("lolo_rho_min",min(lolo)),("lolo_rho_max",max(lolo)),
 ("same_direction_all_frac",round(sd_all,3)),("same_direction_all_n",len(P)),
 ("same_direction_high_frac",round(sd_hi,3)),("same_direction_high_n",int(P.high_effect_pair.sum())),
 ("central_display_limit",round(climit,4)),("pairs_shown_central",n_shown),("pairs_outside_central",n_out),
 ("percent_shown_central",round(pct_shown,2)),("jointly_expressed_n",int(ok.sum())),
 ("jointly_expressed_median_absL",round(float(P.abs_effect_L[ok].median()),4)),
 ("jointly_expressed_median_absS",round(float(P.abs_effect_S[ok].median()),4)),
 ("jointly_expressed_wilcoxon_p",round(wp,4))],columns=["statistic","value"])

# ---------------- focal genes ----------------
gi={g:i for i,g in enumerate(vn.values)}
def classify(eL,eS):
    if np.sign(eL)!=np.sign(eS) and min(abs(eL),abs(eS))>0.03: return "antagonistic"
    if abs(eL)>=2*abs(eS): return "larger L-copy"
    if abs(eS)>=2*abs(eL): return "larger S-copy"
    return "concordant"
focal=["lum","cst3","ctsb","lpl","psap"]; rows=[]
for g in focal:
    jL,jS=gi[f"{g}.L"],gi[f"{g}.S"]; full=classify(eff[jL],eff[jS]); cls=[]
    for drop in s52+s58:
        k52=[x for x in s52 if x!=drop]; k58=[x for x in s58 if x!=drop]; e=eff_from(k52,k58); cls.append(classify(e[jL],e[jS]))
    rows.append({"gene":g,"descriptive_class":full,"effect_L":round(float(eff[jL]),3),"effect_S":round(float(eff[jS]),3),
        "expression_L":round(float(expr[jL]),3),"expression_S":round(float(expr[jS]),3),
        "low_expression_L":bool(expr[jL]<=0.1),"low_expression_S":bool(expr[jS]<=0.1),
        "lolo_classes":"; ".join(cls),"stable":bool(all(x==full for x in cls))})
BG=pd.DataFrame(rows)

SD.mkdir(parents=True,exist_ok=True)
P.to_csv(SD/"supplementary_figure3_pair_effects.tsv",sep="\t",index=False)
agg.to_csv(SD/"supplementary_figure3_aggregate_stats.tsv",sep="\t",index=False)
BG.to_csv(SD/"supplementary_figure3_focal_genes.tsv",sep="\t",index=False)
checks={"pairs":len(P)==7702,"same_dir_all":abs(sd_all-0.636)<0.002,"high_effect_n":int(P.high_effect_pair.sum())==1564,
    "same_dir_high":abs(sd_hi-0.790)<0.003,"lolo":lolo==[0.464,0.486,0.495,0.534,0.434],
    "focal_stable":bool(BG.stable.all()),"central_pct":abs(pct_shown-98.4)<0.6}
print("CHECKS:",checks,"| climit=%.4f shown=%d out=%d pct=%.2f"%(climit,n_shown,n_out,pct_shown))

# ---------------- figure ----------------
journal_style()
fig=plt.figure(figsize=(7.20,3.75))                   # final-width rendering for manuscript scale
outer=fig.add_gridspec(1,3,width_ratios=[0.37,0.30,0.33],wspace=0.50,left=0.062,right=0.978,bottom=0.255,top=0.77)
axA=fig.add_subplot(outer[0,0]); axB=fig.add_subplot(outer[0,1])
csub=outer[0,2].subgridspec(1,2,width_ratios=[0.80,0.20],wspace=0.06)
axC=fig.add_subplot(csub[0,0]); axC2=fig.add_subplot(csub[0,1])
XL="equal-library expression effect (stage 52 − 58)"

# Panel a: central hexbin (log density) + full-range inset
axA.plot([-climit,climit],[-climit,climit],"--",color=CORAL,lw=0.9,zorder=1)
axA.axhline(0,color=LINE,lw=0.7,zorder=0); axA.axvline(0,color=LINE,lw=0.7,zorder=0)
m=P.shown_in_central_panel_a.values
axA.hexbin(P.effect_L[m],P.effect_S[m],gridsize=42,extent=(-climit,climit,-climit,climit),
    cmap=DENS,bins="log",mincnt=1,linewidths=0,zorder=2)
axA.set_xlim(-climit,climit); axA.set_ylim(-climit,climit)
axA.set_xlabel("L-homeolog equal-library\nexpression effect (stage 52 − 58)")
axA.set_ylabel("S-homeolog equal-library\nexpression effect (stage 52 − 58)")
axA.set_title("a  Paired homeolog effects\nρ = 0.483; permutation P < 1×10⁻⁴",loc="left",color=INK,pad=6,fontsize=9.4)
clean(axA)
axA.set_box_aspect(1)
axA.set_anchor("N")
ins=axA.inset_axes([0.66,0.09,0.31,0.31])
fr=float(np.max(np.r_[P.abs_effect_L,P.abs_effect_S]))*1.05
ins.scatter(P.effect_L,P.effect_S,s=1.6,color=BLUE,alpha=0.35,edgecolors="none",rasterized=True)
ins.plot([-fr,fr],[-fr,fr],"--",color=CORAL,lw=0.6); ins.axhline(0,color=LINE,lw=0.5); ins.axvline(0,color=LINE,lw=0.5)
ins.set_xlim(-fr,fr); ins.set_ylim(-fr,fr); ins.set_xticks([]); ins.set_yticks([])
ins.set_title("all 7,702 pairs",fontsize=6.9,color=TEXT,pad=2)
for s in ins.spines.values(): s.set_color("#C4D0D6"); s.set_linewidth(0.6)

# Panel b: horizontal rows
axB.axhspan(1.62,2.38,color="#EEF5F8",alpha=0.72,zorder=0)
axB.axhspan(0.62,1.38,color="#F5F8F9",alpha=0.72,zorder=0)
axB.axhspan(-0.38,0.38,color="#E7F4F2",alpha=0.78,zorder=0)
axB.axvline(0.5,color=MUTED,lw=0.8,ls=(0,(4,3)),zorder=0)
yy={"rho":2.0,"all":1.0,"hi":0.0}
jit=np.linspace(-0.16,0.16,len(lolo))
axB.plot([min(lolo),max(lolo)],[yy["rho"],yy["rho"]],color=BLUE,lw=1.4,alpha=0.5,zorder=1)
axB.scatter(lolo,np.full(len(lolo),yy["rho"])+jit,s=20,color=BLUE,edgecolor="white",lw=0.4,zorder=3)
axB.scatter([rho],[yy["rho"]],s=64,marker="D",color=NAVY,edgecolor="white",lw=0.7,zorder=4)
axB.text(0.82,yy["rho"]+0.34,"LOLO range 0.43–0.53",fontsize=7.0,color=MUTED,ha="right",va="center")
for key,frac,n in [("all",sd_all,len(P)),("hi",sd_hi,int(P.high_effect_pair.sum()))]:
    axB.plot([0.5,frac],[yy[key],yy[key]],color=LINE,lw=1.6,zorder=1)
    axB.scatter([frac],[yy[key]],s=46,color=TEAL,edgecolor="white",lw=0.7,zorder=3)
    offset,align=(0.014,"left") if frac < 0.70 else (-0.014,"right")
    axB.text(frac+offset,yy[key],f"{frac*100:.1f}%  (n = {n:,})",fontsize=7.0,color=INK,ha=align,va="center")
axB.set_xlim(0.40,0.85); axB.set_ylim(-0.6,2.6)
axB.set_yticks([2,1,0]); axB.set_yticklabels(["Spearman ρ\nfull + LOLO","same direction\nall pairs","same direction\nhigh-effect"],fontsize=7.9)
axB.set_xlabel("fraction  or  Spearman ρ"); axB.set_xticks([0.4,0.5,0.6,0.7,0.8])
axB.set_title("b  Aggregate structure is\nstable to library omission",loc="left",color=INK,pad=6,fontsize=9.4)
clean(axB,xgrid=True)
axB.set_box_aspect(1)
axB.set_anchor("N")

# Panel c: split-axis dumbbell, larger-L group (top) then gap then larger-S
order=["lum","cst3","ctsb",None,"lpl","psap"]; ypos={g:len(order)-1-i for i,g in enumerate(order) if g}
BGi=BG.set_index("gene")
def draw(ax):
    for g,y in ypos.items():
        eL,eS=BGi.loc[g,"effect_L"],BGi.loc[g,"effect_S"]
        ax.plot([eL,eS],[y,y],color="#B9C6CC",lw=1.6,zorder=1)
        for e,low,col in [(eL,BGi.loc[g,"low_expression_L"],NAVY),(eS,BGi.loc[g,"low_expression_S"],TEAL)]:
            ax.scatter([e],[y],s=50,facecolor="white" if low else col,edgecolor=col,lw=1.4,zorder=3)
draw(axC); draw(axC2)
axC.axvline(0,color="#9CAAB2",lw=0.8,zorder=0)
axC.set_xlim(-0.03,0.35); axC2.set_xlim(0.5,1.78)
for ax in (axC,axC2): ax.set_ylim(-0.6,ypos["lum"]+0.6)
axC.set_yticks(list(ypos.values())); axC.set_yticklabels([f"$\\it{{{g}}}$" for g in ypos]); axC2.set_yticks([])
for g,y in ypos.items():
    eL,eS=BGi.loc[g,"effect_L"],BGi.loc[g,"effect_S"]; lab=f"L {eL:+.2f} / S {eS:+.2f}"
    if g=="lum":
        axC.text(-0.02,y,lab,fontsize=6.8,color=TEXT,ha="left",va="center")   # empty low-section lum row
    else:
        axC.text((eL+eS)/2,y+0.32,lab,fontsize=6.7,color=TEXT,ha="center",va="bottom")
axC.spines["right"].set_visible(False); axC2.spines["left"].set_visible(False); axC2.spines["top"].set_visible(False)
d=0.02
for tr in (axC.transAxes,):
    axC.plot([1-d,1+d],[-d,d],transform=tr,color="#8FA0A9",clip_on=False,lw=0.9)
    axC.plot([1-d,1+d],[1-d,1+d],transform=tr,color="#8FA0A9",clip_on=False,lw=0.9)
for tr in (axC2.transAxes,):
    axC2.plot([-d*2.5,d*2.5],[-d,d],transform=tr,color="#8FA0A9",clip_on=False,lw=0.9)
    axC2.plot([-d*2.5,d*2.5],[1-d,1+d],transform=tr,color="#8FA0A9",clip_on=False,lw=0.9)
axC2.set_xticks([0.6,1.7])
axC.set_title("c  Focal genes show\nstable L/S asymmetry",loc="left",color=INK,pad=6,fontsize=9.4)
legend_handles=[Line2D([],[],marker="o",color=NAVY,ls="none",ms=6,label="L copy"),
    Line2D([],[],marker="o",color=TEAL,ls="none",ms=6,label="S copy"),
    Line2D([],[],marker="o",mfc="white",mec=MUTED,color=MUTED,ls="none",ms=6,label="low-expression copy")]
clean(axC); clean(axC2); axC2.spines["bottom"].set_color("#AEBBC2")

# Treat the two broken x-axis segments as one square plotting area. The
# individual segments retain their shared y scale and relative x widths.
p_left=axC.get_position(); p_right=axC2.get_position()
c_width_in=(p_right.x1-p_left.x0)*fig.get_figwidth()
c_height_frac=c_width_in/fig.get_figheight()
c_top=min(p_left.y1,p_right.y1)
c_bottom=c_top-c_height_frac
for axis,pos in ((axC,p_left),(axC2,p_right)):
    axis.set_position([pos.x0,c_bottom,pos.width,c_height_frac])
c_center=p_left.x0+0.5*(p_right.x1-p_left.x0)
legend_y=c_bottom+0.43*c_height_frac
fig.legend(handles=legend_handles,frameon=False,loc="center",
    bbox_to_anchor=(c_center,legend_y),bbox_transform=fig.transFigure,
    fontsize=5.8,handletextpad=0.20,columnspacing=0.42,ncol=3)
fig.text(c_center,max(0.035,c_bottom-0.14),"equal-library expression effect\n(stage 52 − 58)",
    ha="center",va="bottom",fontsize=8.0,color=TEXT,linespacing=1.25)

fig.canvas.draw()
# text overlap audit within each panel
def overlaps(ax):
    r=fig.canvas.get_renderer(); bxs=[]
    for t in ax.texts:
        if t.get_text().strip():
            bb=t.get_window_extent(r); bxs.append((t.get_text()[:18],bb))
    hits=[]
    for i in range(len(bxs)):
        for j in range(i+1,len(bxs)):
            if bxs[i][1].overlaps(bxs[j][1]): hits.append((bxs[i][0],bxs[j][0]))
    return hits
audit={p:overlaps(ax) for p,ax in {"a":axA,"b":axB,"c_low":axC,"c_high":axC2}.items()}
print("TEXT_OVERLAP_AUDIT:",{k:v for k,v in audit.items() if v})

for suf_,kw_ in (("png",{"dpi":360}),("pdf",{}),("svg",{})):
    fig.savefig(FIG/f"supplementary_figure3_homeolog_resolution.{suf_}",facecolor="white",
                bbox_inches="tight",pad_inches=0.06,**kw_)
plt.close(fig)

targets=[HERE/"scripts/render_supplementary_figure3.py",SD/"supplementary_figure3_pair_effects.tsv",
    SD/"supplementary_figure3_aggregate_stats.tsv",SD/"supplementary_figure3_focal_genes.tsv"]+\
    [FIG/f"supplementary_figure3_homeolog_resolution.{e}" for e in ("svg","pdf","png")]
for extra in ("CHANGELOG_FROM_V1.md","FIGURE_VALIDATION.md"):
    if (HERE/extra).exists(): targets.append(HERE/extra)
with open(HERE/"checksums.sha256","w") as fh:
    for t in targets:
        if t.exists(): fh.write(f"{hashlib.sha256(t.read_bytes()).hexdigest()}  {t.relative_to(PACKAGE)}\n")
print("VERIFY_ALL_PASS:",all(checks.values()),"| overlaps:",sum(len(v) for v in audit.values()))
