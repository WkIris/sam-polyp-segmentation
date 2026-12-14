"""Recompute course summary tables from saved predictions. Only Python 3.11+ is needed."""
from pathlib import Path
import argparse
import csv
import hashlib
import math
import statistics as st
import json
from collections import defaultdict


def check(ok, what):
    if not ok:
        raise ValueError(what)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def equal(a, b):
    check(math.isclose(float(a),float(b),rel_tol=0,abs_tol=1.e-8),f"{a} and {b} differ")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    base=args.root
    folder=base/"末轮复验"
    test=csv_rows(base/"正式与历史对照/official.csv")
    official={(r["model"],r["dataset"]):100*float(r["dice" if r["dataset"]=="Kvasir" else "iou"])
              for r in test if r["condition"]=="jitter"}
    check(len(official)==8 and len(test)==16,"Formal table")
    for m,polyp,obj in (("E0",79.91,71.56),("E3",92.33,61.02),("E3_control",93.14,63.19),
                        ("E4_replay",93.65,71.03)):
        check((round(official[m,"Kvasir"],2),round(official[m,"COCO"],2))==(polyp,obj),m)
    with (base/"E4_replay_epoch3.pt").open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==
              "1a1fbebfcb585880e7106e7206d015f33656a74ae56edfed0eadbf77a321146c","Wrong E4")
    print("正式粗框测试 8 项成绩与 E4 权重核对通过")
    audit=json.loads((folder/"audit.json").read_text(encoding="utf-8"))
    check(audit["all_verified"] and audit["totals"]["steps"]==36000, "Incomplete training logs")
    seeds=("42","2026","3407")
    arms=("normal","boxes","mixed","joint")
    runs={s+"_"+a for s in seeds for a in arms}
    vals=csv_rows(folder/"validation.csv")
    probes=csv_rows(folder/"clicks.csv")
    check(len(vals)==12600 and len(probes)==4693,"Expected complete validation and probe panels")
    fields={("Kvasir","jitter"):"K_box",("Kvasir","loose15"):"K_wide15",
            ("Kvasir","loose30"):"K_wide30",("Kvasir","point1"):"K_point",
            ("COCO","jitter"):"C_box",("COCO","point1"):"C_point"}
    scores=defaultdict(dict)
    used=set()
    for r in vals:
        run=r["seed"]+"_"+r["arm"]
        ds,cond,i=r["dataset"],r["condition"],r["image_id"]
        check(run in runs and (run,ds,i,cond) not in used, "Duplicate validation row")
        used.add((run,ds,i,cond))
        if (ds,cond) not in fields:
            continue
        score=100*float(r["dice" if ds=="Kvasir" else "iou"])
        scores[run,fields[ds,cond]][i]=score
        if (ds,cond)==("Kvasir","jitter"):
            scores[run,"K_edge"][i]=100*float(r["boundary_iou"])
        if (ds,cond,r["area_group"])==("COCO","jitter","small"):
            scores[run,"C_small"][i]=score
    prompts={}
    for r in probes:
        run,ds,i=r["model"],r["dataset"],r["image_id"]
        d=ds[0]
        prompt=(r["box_xy"],r["clicks"],r["group"])
        x0,y0,x1,y1=json.loads(r["box_xy"])
        check(0<=x0<x1 and 0<=y0<y1,"Invalid rectangle")
        check(run in runs|{"E3"} and prompts.setdefault((ds,i),prompt)==prompt,"Changed position")
        check(i not in scores[run,d+"_random"],"Duplicate probe")
        v=[100*float(r["rand"+k]) for k in ("1","2","3")]
        for k,x in (("random",st.mean(v)),("minimum",min(v)),("span",max(v)-min(v))):
            scores[run,d+"_"+k][i]=x
        if ds=="Pet":
            scores[run,"P_box"][i]=100*float(r["box"])
            scores[run,"P_point"][i]=100*float(r["deep"])
        elif run!="E3":
            equal(scores[run,d+"_box"][i],100*float(r["box"]))
            equal(scores[run,d+"_point"][i],100*float(r["deep"]))
    for r in csv_rows(base/"正式与历史对照/E3_per_sample.csv"):
        ds,cond,i=r["dataset"],r["condition"],r["image_id"]
        if (ds,cond) not in fields:
            continue
        score=100*float(r["dice" if ds=="Kvasir" else "iou"])
        scores["E3",fields[ds,cond]][i]=score
        if (ds,cond)==("Kvasir","jitter"):
            scores["E3","K_edge"][i]=100*float(r["boundary_iou"])
        if (ds,cond,r["area_group"])==("COCO","jitter","small"):
            scores["E3","C_small"][i]=score
    check(len(prompts)==361 and len(scores)==19*13, "Missing score series")
    for (run,k),data in scores.items():
        n=42 if k=="C_small" else dict(K=150,C=100,P=111)[k[0]]
        check(len(data)==n and all(0<=v<=100 for v in data.values()),(run,k))
    table=csv_rows(folder/"mean_sd.csv")
    check(len(table)==4*21,"Mean count")
    oldsets=csv_rows(folder/"seeds.csv")
    for row in table:
        a,k=row["arm"],row["metric"]
        if k in ("peak_gib","train_minutes"):
            continue
        v=[st.mean(scores[s+"_"+a,k].values()) for s in seeds]
        for s,value in zip(seeds,v):
            equal(row["s"+s],value)
            equal(next(r[k] for r in oldsets if r["arm"]==a and r["seed"]==s),value)
        equal(row["mean"],st.mean(v))
        equal(row["sd"],st.stdev(v))
    differences=csv_rows(folder/"contrasts.csv")
    check(len(differences)==7*19,"Comparison count")
    for row in differences:
        a,b,k=row["arm"],row["control"],row["metric"]
        ds=[]
        for s in seeds:
            x=scores[s+"_"+a,k]
            y=scores[s+"_"+b if b!="E3" else b,k]
            check(x.keys()==y.keys(),"Mismatched IDs")
            ds.append(st.mean(x[i]-y[i] for i in x))
            equal(row["s"+s],ds[-1])
        equal(row["delta_pp"],st.mean(ds))
        equal(row["sd_pp"],st.stdev(ds))
    print("12 次训练、12,600 条末轮验证和 4,693 组框点复测通过")
    print("76 项三种子均值与标准差、133 项配对差值核对通过")


if __name__=="__main__":
    main()
