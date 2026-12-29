import json, pickle, subprocess, sys
import os
from pathlib import Path
import bisect
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

LIBERO_DIR = Path(os.environ.get("FLASH_RUA_LIBERO_DIR") or Path(__file__).resolve().parent).expanduser().resolve()

ROOT = LIBERO_DIR
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"results/v2_full"
MODES = ["sync_baseline","flash_rua"]
LABELS = {"sync_baseline":"Sync Baseline","flash_rua":"FlashRUA (Streaming Median)"}
COLORS = {"sync_baseline":"#D55E00","flash_rua":"#0072B2"}

def load():
    data=json.loads((OUT/"episodes.json").read_text())
    train=[json.loads(l) for l in (ROOT/"runs/spatial_lora/metrics.jsonl").read_text().splitlines() if l.strip()]
    return data,train

def summarize(data,train):
    val=[r for r in train if "test/nll" in r]
    tr=[r for r in train if "train_mean_nll" in r]
    cfg=json.loads((ROOT/"runs/spatial_lora/config.json").read_text())
    best=min(val,key=lambda r:r["test/nll"]) if val else None
    training={
      "model":cfg["model_name"],
      "dataset":"physical-intelligence/libero libero_spatial",
      "train_episodes":410,"val_episodes":22,
      "epochs":cfg["num_epochs"],"steps":len(tr),
      "trained_tokens":sum(r["tokens/trained"] for r in train),
      "cumulative_trained_tokens":train[-1]["tokens/cumulative/trained"],
      "initial_train_nll":tr[0]["train_mean_nll"],
      "final_train_nll":tr[-1]["train_mean_nll"],
      "last_20_train_nll_mean":float(np.mean([r["train_mean_nll"] for r in tr[-20:]])),
      "epoch_mean_train_nll":{str(e+1):float(np.mean([r["train_mean_nll"] for r in tr if r["epoch"]==e])) for e in sorted(set(r["epoch"] for r in tr))},
      "validation":[{"step":r["step"],"nll":r["test/nll"]} for r in val],
      "best_validation":{"step":best["step"],"nll":best["test/nll"]} if best else None,
      "tinker_cost_usd":train[-1]["cost/cumulative_usd"],
      "lora_rank":cfg["lora_rank"],
      "action_chunk":"8 steps x 7 DoF, effort=0"
    }
    bench={}
    for m in MODES:
        rows=data["results"][m]
        n=len(rows)
        steps=sum(r["steps"] for r in rows)
        calls=sum(r["vlm_calls"] for r in rows)
        valid=sum(r["valid_calls"] for r in rows)
        wait=sum(r["blocked_vlm_wait_s"] for r in rows)
        wall=sum(r["wall_s"] for r in rows)
        succ=sum(bool(r["success"]) for r in rows)
        per={}
        for tid in sorted(set(r["task_id"] for r in rows)):
            rr=[r for r in rows if r["task_id"]==tid]
            ss=sum(bool(r["success"]) for r in rr)
            per[str(tid)]={"instruction":rr[0]["instruction"],"successes":ss,"episodes":len(rr),"success_rate":ss/len(rr)}
        bench[m]={
          "episodes":n,"successes":succ,"success_rate":succ/n,"per_task":per,
          "steps":steps,"vlm_calls":calls,"valid_calls":valid,
          "mean_ttft_ms_call_weighted":sum(r["mean_ttft_ms"]*r["vlm_calls"] for r in rows)/calls,
          "mean_full_vlm_ms_call_weighted":sum(r["mean_full_vlm_ms"]*r["vlm_calls"] for r in rows)/calls,
          "mean_ttft_ms_episode_weighted":float(np.mean([r["mean_ttft_ms"] for r in rows])),
          "mean_full_vlm_ms_episode_weighted":float(np.mean([r["mean_full_vlm_ms"] for r in rows])),
          "effective_vlm_ms_per_action":wait*1000/steps,
          "effective_vlm_hz":steps/wait if wait else None,
          "mean_episode_effective_vlm_ms_per_action":float(np.mean([r["effective_vlm_ms_per_action"] for r in rows])),
          "mean_episode_effective_vlm_hz":float(np.mean([r["effective_vlm_hz"] for r in rows])),
          "mean_blocked_vlm_wait_s":wait/n,
          "blocked_pct_of_wall":100*wait/wall,
          "mean_episode_blocked_pct":float(np.mean([100*r["blocked_vlm_wait_s"]/r["wall_s"] for r in rows])),
          "mean_wall_s":wall/n,
          "wall_control_hz":steps/wall,
          "prompt_tokens":sum(r["prompt_tokens"] for r in rows),
          "cached_tokens":sum(r["cached_tokens"] for r in rows),
          "completion_tokens":sum(r["completion_tokens"] for r in rows),
        }
    meta=data["meta"]
    cost={
      "final_full_gpu_s":meta["gpu_elapsed_s"],
      "final_full_usd":meta["est_h100_cost_usd"],
      "h100_usd_per_hour":3.95
    }
    return {"training":training,"benchmark":bench,"cost":cost}

def chart(s):
    data,train=load()
    plt.rcParams.update({
      "font.family":"DejaVu Sans","font.size":10.5,
      "axes.titlesize":13,"axes.titleweight":"bold","axes.titlelocation":"left",
      "axes.spines.top":False,"axes.spines.right":False,
      "axes.edgecolor":"#555555","axes.labelcolor":"#222222",
      "text.color":"#222222","xtick.color":"#333333","ytick.color":"#333333",
      "figure.facecolor":"white","savefig.facecolor":"white"
    })
    fig,axs=plt.subplots(2,2,figsize=(15,11))
    b=s["benchmark"]
    fig.suptitle("Inkling-2-Mini LoRA (BF16 Experts) on LIBERO-Spatial: Sync vs FlashRUA",fontsize=17,fontweight="bold",y=.985)
    c=s["cost"]
    subtitle="Tinker SFT: 3 epochs, %d steps, $%.2f   |   Modal H100 benchmark: %.1f GPU s, estimated $%.4f" % (
        s["training"]["steps"],s["training"]["tinker_cost_usd"],c["final_full_gpu_s"],c["final_full_usd"])
    fig.text(.5,.945,subtitle.replace("$",r"\$"),ha="center",fontsize=11,color="#444444")

    ax=axs[0,0]
    x=np.array([r["step"] for r in train]); y=np.array([r["train_mean_nll"] for r in train])
    ax.plot(x,y,color="#0072B2",alpha=.25,lw=.9,label="Train NLL (per step)")
    w=15
    smooth=np.convolve(y,np.ones(w)/w,mode="valid")
    ax.plot(x[w-1:],smooth,color="#0072B2",lw=2,label="Train NLL (15-step trailing mean)")
    v=s["training"]["validation"]
    if v:
        ax.plot([r["step"] for r in v],[r["nll"] for r in v],color="#B04A94",marker="o",ms=4.5,lw=1.8,label="Validation NLL")
        best=s["training"]["best_validation"]
        ax.annotate(f"Best val: {best['nll']:.3f}",(best["step"],best["nll"]),xytext=(best["step"]-100,best["nll"]-.38),
                    fontsize=9.5,color="#8e3d78",arrowprops=dict(arrowstyle="-",color="#8e3d78",lw=.8))
    for e in sorted(set(r["epoch"] for r in train))[1:]:
        first=next(r["step"] for r in train if r["epoch"]==e)
        ax.axvline(first,color="#888888",ls=":",lw=1)
        ax.text(first+4,.98,f"Epoch {e+1}",transform=ax.get_xaxis_transform(),va="top",fontsize=9,color="#666666")
    ax.set(title="(a) Tinker LoRA training and validation loss",xlabel="Training step (zero-indexed)",ylabel="Negative log-likelihood",ylim=(0,2.45),xlim=(0,x[-1]))
    ax.legend(frameon=False,fontsize=9,loc="lower left")

    ax=axs[0,1]
    tasks=sorted(set(b[MODES[0]]["per_task"])|set(b[MODES[1]]["per_task"]),key=int)
    cats=tasks+["overall"]
    xx=np.arange(len(cats)); bw=.38
    for i,m in enumerate(MODES):
        vals=[]; counts=[]
        for t in cats:
            d=b[m] if t=="overall" else b[m]["per_task"].get(t)
            vals.append(100*d["success_rate"] if d else 0)
            counts.append(f"{d['successes']}/{d['episodes']}" if d else "—")
        pos=xx+(i-.5)*bw
        ax.bar(pos,vals,bw,color=COLORS[m],label=LABELS[m],zorder=3)
        for p,val,ct in zip(pos,vals,counts):
            ax.text(p,val+2,ct,ha="center",va="bottom",fontsize=7.8,rotation=90,color=COLORS[m])
    ax.set_xticks(xx,[f"T{t}" for t in tasks]+["All"])
    ax.set(title="(b) Task success rate",xlabel="LIBERO-Spatial task",ylabel="Success rate (%)",ylim=(0,132),yticks=[0,20,40,60,80,100])
    ax.axvline(len(tasks)-.5,color="#aaaaaa",ls="--",lw=.8)
    ax.legend(frameon=False,fontsize=9,ncol=2,loc="upper center")
    if all(b[m]["successes"]==0 for m in MODES):
        ax.text(.5,.5,"No successful episodes in either mode",transform=ax.transAxes,ha="center",va="center",fontsize=12,color="#555555")

    ax=axs[1,0]
    groups=[
      ("Mean TTFT","mean_ttft_ms_call_weighted"),
      ("Mean full VLM call","mean_full_vlm_ms_call_weighted"),
      ("Effective VLM / action","effective_vlm_ms_per_action")]
    xx=np.arange(len(groups)); bw=.34
    maxlat=max(b[m][k] for m in MODES for _,k in groups)
    for i,m in enumerate(MODES):
        vals=[b[m][k] for _,k in groups]
        pos=xx+(i-.5)*bw
        ax.bar(pos,vals,bw,color=COLORS[m],label=LABELS[m],zorder=3)
        for j,(p,val) in enumerate(zip(pos,vals)):
            txt=f"{val:.2f} ms" if val<10 else f"{val:.1f} ms"
            if j==2 and b[m]["effective_vlm_hz"] is not None:
                txt+="\n(%.1f Hz)" % b[m]["effective_vlm_hz"]
            if j==2:
                txt=(f"{val:.1f} ms")
                if b[m]["effective_vlm_hz"] is not None:
                    txt="%.1f ms" % val + chr(10) + "%.1f Hz" % b[m]["effective_vlm_hz"]
            ax.text(p,val+maxlat*.015,txt,ha="center",va="bottom",fontsize=9)
    ax.set_xticks(xx,[g[0] for g in groups])
    ax.set(title="(c) VLM latency (lower is better)",ylabel="Latency (ms)",ylim=(0,maxlat*1.28 if maxlat>0 else 1))
    ax.legend(frameon=False,fontsize=9,loc="upper right")

    ax=axs[1,1]
    xx=np.arange(2); bw=.34
    mx=max(b[m]["mean_wall_s"] for m in MODES)
    for i,m in enumerate(MODES):
        vals=[b[m]["mean_blocked_vlm_wait_s"],b[m]["mean_wall_s"]]
        pos=xx+(i-.5)*bw
        ax.bar(pos,vals,bw,color=COLORS[m],label=LABELS[m],zorder=3)
        for j,(p,val) in enumerate(zip(pos,vals)):
            txt=f"{val:.2f} s"
            if j==0: txt+="\n(%.1f%% of wall)" % b[m]["blocked_pct_of_wall"]
            ax.text(p,val+mx*.012,txt,ha="center",va="bottom",fontsize=10)
    ax.set_xticks(xx,["Blocked VLM wait","Total wall-clock time"])
    ax.set(title="(d) Mean time per episode (lower is better)",ylabel="Seconds per episode",ylim=(0,mx*1.28))
    ax.legend(frameon=False,fontsize=9,loc="upper left")

    for ax in axs.flat:
        ax.grid(axis="y",color="#dddddd",lw=.8,zorder=0)
        ax.set_axisbelow(True)
    fig.text(.5,.012,"Sync TTFT equals full-call latency because the sync baseline uses non-streaming requests. Effective VLM time = total blocked VLM wait / total actions.",ha="center",fontsize=9.5,color="#555555")
    fig.tight_layout(rect=(0,.03,1,.93),h_pad=3,w_pad=3)
    fig.savefig(OUT/"tinker_libero_comparison_chart.png",dpi=200)
    plt.close(fig)

def normalize(videos,data):
    out={}
    for m in MODES:
        out[m]={}
        for k,v in videos.get(m,{}).items():
            if isinstance(v,dict):
                e=dict(v)
            else:
                tid,tr=int(k),0
                match=next((r for r in data["results"][m] if r["task_id"]==tid and r["trial"]==tr),{})
                e={"task_id":tid,"trial":tr,"instruction":match.get("instruction",""),
                   "success":bool(v[-1][4]) if v else False,
                   "steps":v[-1][2] if v else 0,"frames":v}
            if e["frames"]:
                out[m][(int(e["task_id"]),int(e["trial"]))]=e
    return out

def choose(v,data):
    common=sorted(set(v[MODES[0]])&set(v[MODES[1]]))
    if not common:
        raise RuntimeError("No episode recorded for both modes")
    def score(k):
        a,b=v[MODES[0]][k],v[MODES[1]][k]
        agreement=0
        for m in MODES:
            r=next((r for r in data["results"][m] if (r["task_id"],r["trial"])==k),None)
            if r and bool(r["success"])==bool(v[m][k]["success"]): agreement+=1
        return (int(bool(a["success"]))+int(bool(b["success"])),agreement,-k[0],-k[1])
    return max(common,key=score)

def video(data):
    with open(OUT/"recorded_videos.pkl","rb") as f:
        raw=pickle.load(f)
    v=normalize(raw,data)
    k=choose(v,data)
    eps=[v[m][k] for m in MODES]
    print("Available recordings:", {m:{str(kk):{"success":e["success"],"steps":e["steps"],"frames":len(e["frames"])} for kk,e in v[m].items()} for m in MODES})
    print("Selected:",k,eps[0]["instruction"])

    W,H=1056,736
    fps=20
    font=lambda size,bold=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",size)
    f_title,f_mode,f_body,f_small=font(23,True),font(24,True),font(18),font(15)
    times=[[float(fr[0]) for fr in e["frames"]] for e in eps]
    end=max(t[-1] for t in times)
    speed=max(1,int(np.ceil(end/20)))
    n=int(np.ceil(end/speed*fps))+1
    hold=2*fps

    def render(t):
        im=Image.new("RGB",(W,H),(18,22,29))
        d=ImageDraw.Draw(im)
        d.text((16,12),f"LIBERO-Spatial | Task {k[0]}, trial {k[1]}",font=f_title,fill="white")
        clock=f"Elapsed {min(t,end):.2f} s"
        d.text((W-16-d.textlength(clock,font=f_body),16),clock,font=f_body,fill=(210,216,225))
        ins=eps[0]["instruction"]
        size=17
        while d.textlength(ins,font=font(size))>W-32 and size>10: size-=1
        d.text((16,46),ins,font=font(size),fill=(200,207,217))
        for i,m in enumerate(MODES):
            e=eps[i]; x=16+i*528
            idx=max(0,bisect.bisect_right(times[i],t+1e-9)-1)
            fr=e["frames"][idx]
            finished=t+1e-9>=times[i][-1]
            d.rectangle((x,76,x+511,114),fill=COLORS[m])
            d.text((x+12,81),LABELS[m],font=f_mode,fill="white")
            arr=np.asarray(fr[1],dtype=np.uint8)
            im.paste(Image.fromarray(arr).resize((512,512),Image.Resampling.LANCZOS),(x,116))
            d.text((x,638),f"Step {fr[2]} / {e['steps']}    VLM calls: {fr[3]}",font=f_body,fill="white")
            if finished:
                status=("SUCCESS" if e["success"] else "FAILURE")+f"  |  ended at {times[i][-1]:.2f} s"
                col=(80,210,130) if e["success"] else (255,115,105)
            else:
                status="Running"
                col=(220,225,232)
            d.text((x,666),f"Status: {status}",font=f_body,fill=col)
            final="Success" if e["success"] else "Failure"
            d.text((x,691),f"Recorded outcome: {final}",font=f_small,fill=(190,197,207))
        foot=f"Separate recorded replay, synchronized by elapsed wall-clock time. Playback: {speed}x."
        d.text((16,716),foot,font=font(13),fill=(165,173,185))
        return im

    path=OUT/"tinker_libero_vs_baseline_sidebyside.mp4"
    cmd=["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(fps),"-i","-","-an","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for j in range(n):
        p.stdin.write(render(min(end,j*speed/fps)).tobytes())
    last=render(end).tobytes()
    for _ in range(hold): p.stdin.write(last)
    p.stdin.close()
    if p.wait()!=0: raise RuntimeError("ffmpeg failed")

    indices=[round(q*(n-1)) for q in np.linspace(0,1,5)]
    frames=[]
    for idx in indices:
        filt="select=eq(n," + chr(92) + "," + str(idx) + ")"
        # Use eq with a quoted expression to avoid filtergraph comma parsing.
        filt="select='eq(n," + str(idx) + ")'"
        rawf=subprocess.check_output(["ffmpeg","-loglevel","error","-i",str(path),"-vf",filt,"-vframes","1","-f","rawvideo","-pix_fmt","rgb24","-"])
        frames.append(Image.frombytes("RGB",(W,H),rawf))
    tw,th=792,552
    gap=16
    sheet=Image.new("RGB",(3*tw+4*gap,2*th+3*gap+70),"white")
    d=ImageDraw.Draw(sheet)
    d.text((gap,18),f"LIBERO-Spatial task {k[0]}, trial {k[1]} — Sync Baseline vs FlashRUA",font=font(30,True),fill=(25,25,25))
    for i,fr in enumerate(frames):
        row=0 if i<3 else 1
        col=i if i<3 else i-3
        offset=0 if row==0 else (tw+gap)//2
        sheet.paste(fr.resize((tw,th),Image.Resampling.LANCZOS),(gap+offset+col*(tw+gap),70+gap+row*(th+gap)))
    sheet.save(OUT/"tinker_libero_keyframes.png")
    return {"task_id":k[0],"trial":k[1],"instruction":eps[0]["instruction"],"playback_speed":speed,
            "modes":{m:{"success":v[m][k]["success"],"steps":v[m][k]["steps"],"recorded_end_s":float(v[m][k]["frames"][-1][0])} for m in MODES},
            "keyframe_indices":indices}

if __name__=="__main__":
    data,train=load()
    s=summarize(data,train)
    chart(s)
    s["video"]=video(data)
    (OUT/"summary_metrics.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2))
