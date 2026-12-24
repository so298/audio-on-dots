#!/usr/bin/env python3
"""Reproduce CPU profile SVGs from this repository's checked-in logs.

No models, media, or remote data are needed. Single-run measurements on a shared
VM; labels distinguish warm, cold, and inclusive layer timers.
"""
import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False, "axes.grid": True,
    "grid.alpha": 0.18, "axes.axisbelow": True,
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "text.color": "#182d43", "axes.labelcolor": "#344c63",
    "xtick.color": "#52677b", "ytick.color": "#52677b",
    "svg.fonttype": "none", "svg.hashsalt": "audio-on-dots",
    "legend.frameon": False,
})
BASE, BLUE, TEAL, GOLD, GRAY, RED = "#94a3b8", "#3675be", "#008e91", "#e9a23b", "#cbd5e1", "#d14c59"

def read(path):
    return (ROOT / path).read_text()

def obj(path):
    return json.loads(read(path))

def floats(pattern, s):
    m = re.search(pattern, s)
    if not m:
        raise ValueError(f"missing pattern: {pattern}")
    return tuple(float(v) for v in m.groups())

def save(fig, name, title, subtitle):
    fig.suptitle(title, x=.06, y=.985, ha="left", fontsize=20, fontweight="bold")
    fig.text(.06, .905, subtitle, ha="left", fontsize=10, color="#52677b")
    fig.subplots_adjust(top=.81, bottom=.12, left=.155, right=.97, hspace=.44, wspace=.47)
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "audio-on-dots profile plotter"})
    path = OUT / name
    # Matplotlib emits trailing spaces inside multiline SVG path attributes.
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)

def mark(ax, bars, fmt="{:.2f}", horizontal=False):
    ax.bar_label(bars, labels=[fmt.format(v.get_width() if horizontal else v.get_height()) for v in bars], padding=3, fontsize=9)

def hbars(ax, labels, vals, colors, unit, fmt="{:.2f}"):
    y = np.arange(len(labels))
    b = ax.barh(y, vals, color=colors, height=.65)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel(unit)
    ax.grid(axis="y", visible=False)
    mark(ax,b,fmt,True)

def vae_pass(path, n):
    return floats(rf"pass={n} frames=\d+ wall=([\d.]+) prepare=([\d.]+) conv=([\d.]+) other=([\d.]+)", read(path))

def vae_rss(path):
    return floats(r"maxrss_kib=(\d+)", read(path))[0] / 1048576

def vae_block(path):
    rows = read(path).split("pass=1 frames=")[-1].splitlines()
    return {r[0]: float(r[1]) for r in csv.reader(rows[2:]) if len(r) == 3}

def lm(path):
    s=read(path)
    pre, t, rate, total, rss = floats(r"prefill=\d+ ([\d.]+)s decode_steps=\d+ ([\d.]+)s \(([\d.]+) tok/s\).*?total=([\d.]+)s peak_rss_kib=(\d+)", s)
    pack=re.search(r"\bpack=([\d.]+)s",s)
    return dict(prefill=pre, decode=t, rate=rate, total=total, rss=rss/1048576, pack=float(pack.group(1)) if pack else 0)

def dit_ref():
    s=read("dit/results/full-summary.txt")
    return [floats(r"reference velocity 0 wall ([\d.]+)s", s)[0],
            floats(r"reference velocity 1 wall ([\d.]+)s", s)[0]],floats(r"peak_rss_kib (\d+)",s)[0]/1048576

def dit_native():
    s=read("dit/results/final-summary.txt")
    rows=[(int(i),float(t),float(m)) for i,t,m in re.findall(r"native velocity (\d+) wall ([\d.]+)s mat ([\d.]+)s",s)]
    return rows,floats(r"peak_rss_kib (\d+)",s)[0]/1048576

# ---- VAE: same latent and full tile ----
baseline_logs = ["benchmarks/decode-200.log", "benchmarks/decode-200-blas.log"]
base_t=[floats(r"Decoded:.*?, (\d+) ms",read(p))[0]/1000 for p in baseline_logs]
base_rss=[json.loads(read(p).strip().splitlines()[-1])["max_rss_kib"]/1048576 for p in baseline_logs]
simd=obj("simd/results/v2-f32-k192-200-profile.json")
strict=vae_pass("native/results/strict-200.txt",1)
fast=vae_pass("native/results/fast-200.txt",1)
cold=vae_pass("native/results/fast-200.txt",0)
labels=["GGML stock","GGML + SGEMM","Custom AVX-512","Native strict (warm)","Native-fast (cold)","Native-fast (warm)"]
times=base_t+[simd["decode_seconds"],strict[0],cold[0],fast[0]]
colors=[BASE,BLUE,BLUE,TEAL,GOLD,TEAL]
fig,ax=plt.subplots(2,2,figsize=(13,8.4))
hbars(ax[0,0],labels,times,colors,"Decoder time (s)")
ax[0,0].set_title("8 s audio • 200-frame tile",loc="left",fontweight="bold")
p=[strict,fast]
x=np.arange(2)
bottom=np.zeros(2)
for i,label,c in [(2,"Convolution + allocation",BLUE),(3,"Other",TEAL),(1,"Prepare",GOLD)]:
    vals=np.array([v[i] for v in p])
    b=ax[0,1].bar(x,vals,bottom=bottom,color=c,label=label,width=.55)
    for j,v in enumerate(vals):
        if v>.1: ax[0,1].text(j,bottom[j]+v/2,f"{v:.2f}s",ha="center",va="center",color="white",fontweight="bold")
    bottom+=vals
ax[0,1].set_xticks(x,["Native strict","Native-fast"])
ax[0,1].set_ylabel("Warm seconds")
ax[0,1].set_title("Where the native speedup came from",loc="left",fontweight="bold")
ax[0,1].legend(loc="upper right",fontsize=9)
vaemem=base_rss+[simd["rss_kib"]/1048576,vae_rss("native/results/strict-200.txt"),vae_rss("native/results/fast-200.txt")]
hbars(ax[1,0],["GGML stock","GGML + SGEMM","Custom AVX-512","Native strict","Native-fast"],vaemem,[BASE,BLUE,BLUE,TEAL,TEAL],"Peak process RSS (GiB)")
ax[1,0].set_title("Memory footprint • 8 s fixture",loc="left",fontweight="bold")
t30=vae_pass("native/results/fast-750.txt",0)[0]
b30=floats(r"source .*: ([\d.]+) s VAE",read("native/results/fast-750.txt"))[0]
hbars(ax[1,1],["GGML + SGEMM","Native-fast (cold)"],[b30,t30],[BASE,TEAL],"Decoder time (s)")
ax[1,1].set_title("30 s audio • 128/16 chunk/overlap",loc="left",fontweight="bold")
save(fig,"vae-overview.svg","VAE | Same-latent performance","8 worker threads · single measurements · cold and warm explicitly labeled · 30 s uses a separate matched fixture")

# ---- VAE block costs / nominal compute ----
s=vae_block("native/results/strict-200-profile.txt"); f=vae_block("native/results/fast-200-profile.txt")
cost=list(csv.DictReader(read("native/graph-cost-200.csv").splitlines()))[:-1]
names=[r["block"] for r in cost]
short=[n.replace("decoder_stream.","stream ").replace("_block","").replace("_conv"," conv") for n in names]
flop=np.array([float(r["nominal_gflops"]) for r in cost])
stime=np.array([s[n] for n in names]); ftime=np.array([f[n] for n in names])
fig,ax=plt.subplots(1,2,figsize=(13,6.1))
y=np.arange(len(names))
ax[0].barh(y-.18,stime,height=.33,color=BASE,label="Strict")
ax[0].barh(y+.18,ftime,height=.33,color=TEAL,label="Fast")
ax[0].set_yticks(y,short); ax[0].invert_yaxis(); ax[0].set_xlabel("Convolution bucket time (s)")
ax[0].grid(axis="y",visible=False); ax[0].legend();ax[0].set_title("Warm profile • summed by block",loc="left",fontweight="bold")
ax[1].barh(y,flop/ftime,color=[TEAL if n.endswith((".5",".6")) else BLUE for n in names],height=.62)
ax[1].set_yticks(y,short); ax[1].invert_yaxis(); ax[1].set_xlabel("Nominal GFLOP/s (dense estimate / bucket time)")
ax[1].grid(axis="y",visible=False);ax[1].set_title("Shape-dependent effective compute rate",loc="left",fontweight="bold")
save(fig,"vae-block-profile.svg","VAE | Where the time goes","8 s, warm · bucket includes allocation and dispatch · nominal FLOPs include padded work, not hardware counter measurements")

# ---- LM speed/accuracy ----
lm_data=[lm("lm/results/"+n) for n in ["baseline-real.txt","packed-real.txt","opt-4-real.txt","opt-8-real.txt"]]
labs=["GGML","Packed v1","Grouped tile 4","Grouped tile 8"]
x=np.arange(4)
fig,ax=plt.subplots(2,2,figsize=(13,8.4))
b=ax[0,0].bar(x,[d["rate"] for d in lm_data],color=[BASE,BLUE,TEAL,TEAL],width=.62)
mark(ax[0,0],b);ax[0,0].set_ylim(0,21);ax[0,0].set_xticks(x,labs,rotation=12);ax[0,0].set_ylabel("Tokens / second")
ax[0,0].set_title("Steady teacher-forced decode",loc="left",fontweight="bold")
bottom=np.zeros(4)
for vals,label,c in [([max(0,d["total"]-d["prefill"]-d["decode"]) for d in lm_data],"Load / other",GRAY),([d["pack"] for d in lm_data],"Prepack (in prefill)",GOLD),([d["prefill"]-d["pack"] for d in lm_data],"Prefill excl. pack",BLUE),([d["decode"] for d in lm_data],"32-step decode",TEAL)]:
    ax[0,1].bar(x,vals,bottom=bottom,color=c,width=.62,label=label);bottom+=vals
ax[0,1].set_xticks(x,labs,rotation=12);ax[0,1].set_ylabel("Cold run wall time (s)")
ax[0,1].set_title("233 input tokens + 32 decode steps",loc="left",fontweight="bold");ax[0,1].legend(fontsize=8,ncol=2)
b=ax[1,0].bar(x,[d["rss"] for d in lm_data],color=[BASE,BLUE,TEAL,TEAL],width=.62);mark(ax[1,0],b)
ax[1,0].set_ylim(0,3.3);ax[1,0].set_ylabel("Peak RSS (GiB)");ax[1,0].set_xticks(x,labs,rotation=12);ax[1,0].set_title("No GGML load buffer in native path",loc="left",fontweight="bold")
steps=obj("lm/results/opt-4-accuracy.json")["per_step"]
xx=np.array([r["step"] for r in steps]);tv=np.array([r["total_variation"] for r in steps]);bad=np.array([not r["top1"] for r in steps])
ax[1,1].plot(xx,tv,color=BLUE,linewidth=1.8);ax[1,1].scatter(xx[bad],tv[bad],color=RED,s=43,label="Different argmax (3/33)",zorder=3)
ax[1,1].axhline(tv.mean(),linestyle="--",color=TEAL,label=f"Mean {tv.mean():.3f}")
ax[1,1].set_ylim(0,max(tv)*1.25);ax[1,1].set_xlabel("Evaluation index (0 = prefill)");ax[1,1].set_ylabel("Softmax total variation (T=1)")
ax[1,1].set_title("Numerical divergence vs GGML",loc="left",fontweight="bold");ax[1,1].legend(fontsize=8)
save(fig,"lm-profile.svg","LM | Throughput, loading and accuracy","8 workers · LM uses existing tokens, not sampled generation · 32 decode steps · only one test sequence")

# ---- DiT per-layer final warm pass ----
ref,refmem=dit_ref(); nd,ndmem=dit_native()
raw=read("dit/results/final-profile.txt")
rt=[(int(i),float(t),float(mt)) for i,t,mt in re.findall(r"^layer model\.transformer\.layers\.(\d+)\. T=930 ([\d.]+) mat ([\d.]+)",raw,re.M)]
assert len(rt)==72
layers=rt[-24:]
assert [p[0] for p in layers]==list(range(24))
sec=np.array([l[1] for l in layers]); mat=np.array([l[2] for l in layers]); x=np.arange(24)
fig,ax=plt.subplots(2,2,figsize=(14,8.7),gridspec_kw={"height_ratios":[1,1.15]})
a=ax[0,0];a.bar([0,1],ref,color=BASE,width=.65,label="GGML");b=a.bar([2,3,4],[r[1] for r in nd],color=[GOLD,TEAL,TEAL],width=.65,label="Native")
a.set_xticks(range(5),["Ref 0","Ref 1","Native 0","Native 1","Native 2"]);a.set_ylabel("Seconds / velocity");a.set_title("Cold incl. prep vs warm evaluations",loc="left",fontweight="bold")
a.set_ylim(0,10);mark(a,a.containers[0]);mark(a,b)
a=ax[0,1];b=a.bar([0,1],[refmem,ndmem],width=.48,color=[BASE,TEAL]);mark(a,b);a.set_ylim(0,4.3);a.set_xticks([0,1],["GGML","Native"]);a.set_ylabel("Peak RSS (GiB)");a.set_title("Resident memory",loc="left",fontweight="bold")
# use lower both columns as detailed layer plot
ax[1,0].remove();ax[1,1].remove();gs=ax[0,0].get_gridspec();a=fig.add_subplot(gs[1,:])
a.bar(x,mat*1000,color=BLUE,label="Matrix kernels")
a.bar(x,(sec-mat)*1000,bottom=mat*1000,color=TEAL,label="Other within layer")
a.set_xticks(x);a.set_xlabel("Backbone layer (18–23 refiners)");a.set_ylabel("Wall time (ms)");a.set_title("Final warm velocity: layer breakdown",loc="left",fontweight="bold");a.legend(ncol=2)
a.axvspan(17.5,23.5,color=GOLD,alpha=.08,zorder=0)
save(fig,"dit-profile.svg","DiT | Exact velocity, layer by layer","750 latent frames + 166/12 text tokens, S=930 · 8 workers · native output bit-identical to GGML on this fixture")

# ---- SIMD convolution precision & time ----
variants=[("BF16 v1","v1-bf16"),("FP32 v1","v1-f32"),("FP32 head, K0","v2-f32-k0-200"),("FP32 head, K192","v2-f32-k192-200")]
fig,ax=plt.subplots(1,2,figsize=(13,5.6))
t=[];snr=[];names=[]
for lab,key in variants:
    names.append(lab);t.append(obj(f"simd/results/{key}-profile.json")["decode_seconds"]);snr.append(obj(f"simd/results/{key}-pcm.json")["snr_db"])
hbars(ax[0],names,t,[GOLD,BLUE,TEAL,TEAL],"Decoder time (s)")
ax[0].set_title("GGML-overlay custom kernels",loc="left",fontweight="bold")
hbars(ax[1],names,snr,[GOLD,BLUE,TEAL,TEAL],"PCM16 SNR vs original (dB)")
ax[1].set_title("BF16 was slower and less accurate",loc="left",fontweight="bold")
save(fig,"simd-precision.svg","SIMD | Precision versus performance","8 s matched latent and 200-frame tile · same decoder weights · F32 variants produced byte-identical PCM16")

# ---- 30s E2E: actual complete runs ----
from e2e_30s import measurements
runs = measurements()
fig, ax = plt.subplots(figsize=(13, 4.5))
labels = ["GGML + SGEMM VAE", "GGML + native-fast VAE"]
y = np.arange(2)
left = np.zeros(2)
for key, label, color in [
    ("plan", "LM plan", GOLD), ("music", "LM music tokens", BLUE),
    ("dit", "DiT denoise", "#8057ad"), ("decoder_stage", "VAE incl. setup", TEAL),
    ("other", "Other incl. LM/DiT load", BASE)
]:
    vals = np.array([r[key] for r in runs])
    ax.barh(y, vals, left=left, height=.56, color=color, label=label)
    for i, val in enumerate(vals):
        if val > 25:
            ax.text(left[i] + val/2, i, f"{val:.1f}s", ha="center", va="center",
                    fontsize=10, fontweight="bold", color="white")
    left += vals
for i,r in enumerate(runs):
    ax.text(r["total"] + 7, i, f'{r["total"]:.1f}s', va="center", fontweight="bold")
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, max(left) * 1.16)
ax.set_xlabel("Actual end-to-end wall time (s)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=5, fontsize=9)
fig.suptitle("ACE Music | 30 s end-to-end inference", x=.05, y=.975, ha="left", fontsize=20, fontweight="bold")
fig.text(.05,.865,"8 workers · same request and seeds · 15 DiT steps / 16 evaluations · full 30 s WAV output",fontsize=10,color="#52677b")
fig.subplots_adjust(top=.77,bottom=.31,left=.23,right=.97)
fig.savefig(OUT/"e2e-30s.svg", metadata={"Date":None,"Creator":"audio-on-dots profile plotter"})
path=OUT/"e2e-30s.svg"
path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
plt.close(fig)


# ---- Hardware reference scale: no performance counters ----
ceiling_rows = [r for r in csv.DictReader(read("profiles/results/cpu-ceiling.csv").splitlines()) if r["workers"] == "8"]
def ceiling(name):
    return float(np.median([float(r[name]) for r in ceiling_rows]))
cost = obj("profiles/results/model-cost.json")
lm_music = cost["lm_music"]
read_ref = ceiling("read_gb_s")
fma_ref = ceiling("fp32_fma_gflops")
vnni_ref = ceiling("vnni_int8_gops")
pre = [floats(r"\[LM\] Music prefill: (\d+) ms",read(p))[0]/1000 for p in ["benchmarks/specialized-30s-15steps.log","benchmarks/e2e-30s-native-vae.log"]]
rates = [749/(r["music"]-pf) for r,pf in zip(runs,pre)]
lm_bw = [rate*lm_music["serialized_matrix_bytes_per_token"]/1e9 for rate in rates+[lm_data[0]["rate"],lm_data[2]["rate"]]]
dit_gops = [cost["dit"]["nominal_matrix_ops_per_velocity"]/(r["dit"]/16)/1e9 for r in runs]
dit_gops += [cost["dit"]["nominal_matrix_ops_per_velocity"]/min(r[1] for r in nd[1:])/1e9]
# 128-frame tile, 7 evaluations; includes padded Conv work.
vae_nominal = 7*float(read("profiles/results/vae-cost-128.csv").strip().splitlines()[-1].split(",")[1])
native_conv = floats(r"pass=0 frames=750 wall=[\d.]+ prepare=[\d.]+ conv=([\d.]+)",read("benchmarks/e2e-30s-native-vae.log"))[0]
vae_gflops = [vae_nominal/r["decoder_core"] for r in runs]+[vae_nominal/native_conv]
fig,ax=plt.subplots(1,3,figsize=(16.3,5.7))
hbars(ax[0],["E2E ref","E2E now","Short GGML","Short native","Read ceiling"],lm_bw+[read_ref],[BASE,BLUE,BASE,TEAL,GOLD],"Logical GB/s","{:.1f}")
ax[0].set_title("LM | weight traffic proxy",loc="left",fontweight="bold")
hbars(ax[1],["E2E ref","E2E now","Native warm","VNNI ceiling"],dit_gops+[vnni_ref],[BASE,BLUE,TEAL,GOLD],"Nominal GOP/s","{:.0f}")
ax[1].set_title("DiT | backbone projections",loc="left",fontweight="bold")
hbars(ax[2],["E2E ref","E2E now","Conv bucket","FMA ceiling"],vae_gflops+[fma_ref],[BASE,BLUE,TEAL,GOLD],"Nominal GFLOP/s","{:.0f}")
ax[2].set_title("VAE | Conv compute",loc="left",fontweight="bold")
save(fig,"compute-bandwidth.svg","ACE Music | Compute and bandwidth context","8 workers · gold = synthetic VM reference · model values are shape-based estimates / measured time, not hardware-counter utilization")

print(f"Wrote {len(list(OUT.glob('*.svg')))} SVG figures")
