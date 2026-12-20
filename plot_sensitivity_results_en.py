import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
METHOD_STYLE = {
    "quota_greedy": ("Quota greedy", "#8c96a6", "--", 1.2),
    "interleaved_quota": ("Interleaved quota", "#4e79a7", "-.", 1.3),
    "multistart_quota": ("Multi-start quota", "#f28e2b", "-", 1.5),
    "service_lns": ("Service-preserving LNS", "#59a14f", ":", 1.6),
    "dynamic_barrier": ("Dynamic barrier (no exchange)", "#76b7b2", "--", 1.8),
    "final_budgeted": ("Final budgeted exchange", "#d62728", "-", 2.7),
}
out=Path('results')
summary=list(csv.DictReader(open(out/'sensitivity_summary.csv')))
fig, axes = plt.subplots(2,3, figsize=(15.5,9.2))
dims=[
 ("load","Load scale","Load scale",0.50,[0.35,0.65]),
 ("m","Active-beam budget $M_{\\mathrm{DL}}=M_{\\mathrm{UL}}$","$M_{\\mathrm{DL}}=M_{\\mathrm{UL}}$",64,[32,96]),
 ("c_ack","HARQ-ACK capacity $C_{\\mathrm{ACK}}$","$C_{\\mathrm{ACK}}$",8,[4,16]),
 ("interference_limit","Cumulative interference limit $I_{\\max}$","$I_{\\max}$",0.25,[0.15,0.35]),
 ("gamma_min","Hard isolation angle $\\gamma_{\\min}$ (deg)","$\\gamma_{\\min}$ (deg)",6.5,[5.5,7.5]),
 ("ssb_window","SSB window width (ms)","SSB window (ms)",5.0,[2.5]),
]
base={r["method"]:r for r in summary if r["dimension"]=="base"}
for ax,(dim,title,xlabel,base_val,default_vals) in zip(axes.flat,dims):
    for method,(label,color,ls,lw) in METHOD_STYLE.items():
        pts=[(base_val,float(base[method]["mean_net_mbps"]))]
        for r in summary:
            if r["dimension"]==dim and r["method"]==method:
                pts.append((float(r["value"]),float(r["mean_net_mbps"])))
        pts.sort(); xs,ys=zip(*pts)
        ax.plot(xs,ys,linestyle=ls,marker="o",markersize=4.5,color=color,linewidth=lw,label=label)
    ax.set_title(title,fontsize=11); ax.set_xlabel(xlabel,fontsize=9.5)
    ax.set_ylabel("Mean net throughput (Mbit/s)",fontsize=9); ax.grid(alpha=0.25)
    vals=sorted(set([base_val]+default_vals+[float(r["value"]) for r in summary if r["dimension"]==dim]))
    ax.set_xticks(vals); ax.tick_params(labelsize=8.5)
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=3,fontsize=9.5,frameon=True,bbox_to_anchor=(0.5,1.02))
fig.suptitle("Strong baselines and parameter sensitivity on representative 313-beam epochs",fontsize=14,y=1.06)
fig.tight_layout(); fig.savefig(out/'tech_report_sensitivity_313.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(fig)

fig,ax=plt.subplots(figsize=(9.2,4.4))
methods=["quota_greedy","interleaved_quota","multistart_quota","service_lns","dynamic_barrier","final_budgeted"]
labels=[METHOD_STYLE[m][0] for m in methods]
values=[float(base[m]["mean_net_mbps"]) for m in methods]
mins=[float(base[m]["mean_min_beam_pct"]) for m in methods]
colors=[METHOD_STYLE[m][1] for m in methods]
x=np.arange(len(methods)); bars=ax.bar(x,values,color=colors,alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels(labels,rotation=15,ha="right",fontsize=9)
ax.set_ylabel("Mean net throughput over 5 epochs (Mbit/s)")
ax.set_title("Stronger-baseline comparison (313 beams, 5 representative epochs)",fontsize=12)
ax.grid(axis="y",alpha=0.25)
for bar,v in zip(bars,values):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+15,f"{v:.0f}",ha="center",va="bottom",fontsize=8.5)
ax2=ax.twinx(); ax2.plot(x,mins,color="#222222",marker="s",linewidth=1.2,label="Mean weakest-beam service")
ax2.set_ylabel("Mean weakest-beam net service (%)"); ax2.set_ylim(0,100); ax2.legend(loc="upper left",fontsize=8.5)
fig.tight_layout(); fig.savefig(out/'tech_report_sensitivity_baselines.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(fig)

rows=list(csv.DictReader(open(out/'sensitivity_exact_small.csv')))
scales=sorted(set(float(r["value"]) for r in rows))
methods=["quota_greedy","interleaved_quota","multistart_quota","service_lns","dynamic_barrier","final_budgeted","exact_milp"]
fig,ax=plt.subplots(figsize=(10.5,4.6)); width=0.8/len(methods); x=np.arange(len(scales))
for i,m in enumerate(methods):
    vals=[]
    for s in scales:
        hit=[r for r in rows if r["method"]==m and float(r["value"])==s]
        vals.append(float(hit[0]["net_mbps"]) if hit else 0.0)
    label,color,_,_=METHOD_STYLE.get(m,("Exact MILP","#333333","-",1.5))
    ax.bar(x+(i-(len(methods)-1)/2)*width,vals,width,label=label,color=color)
ax.set_xticks(x); ax.set_xticklabels([f"{s:.2f}" for s in scales])
ax.set_xlabel("Demand scale"); ax.set_ylabel("Net throughput (Mbit/s)")
ax.set_title("Small 7-beam exact MILP benchmark (30% service floor)",fontsize=12)
ax.grid(axis="y",alpha=0.25); ax.legend(fontsize=8.5,ncol=4)
fig.tight_layout(); fig.savefig(out/'tech_report_sensitivity_exact_small.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close(fig)
print('ok')
