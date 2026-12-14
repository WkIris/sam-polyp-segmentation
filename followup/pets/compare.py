"""Aggregate frozen natural-image panels, averaging independent clicks before resampling."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"followup"))
from analyze import RUNS, OUT, rows, dump, check, save, compare

ARMS=("E0","E4","loose","boxes","mixed","mask","dual")
METRICS=("box_iou","point_iou","random_iou")


def panel(folder, dataset, runs, out):
    pets=dataset=="Pet"
    n=111 if pets else 100
    scores={}
    for arm in ARMS:
        lines=list(rows(folder/f"{arm}_{dataset}.csv"))
        table={r["image_id"]:r for r in lines}
        check(len(table)==len(lines)==n, "Invalid panel IDs")
        check(all(r["model"]==arm and r["dataset"]==dataset for r in lines), "Wrong model or panel")
        for r in lines:
            check(all(0<=float(r[c])<=1 for c in (*METRICS,"rand1","rand2","rand3")), "Invalid IoU")
            avg=sum(float(r[c]) for c in ("rand1","rand2","rand3"))/3
            check(abs(avg-float(r["random_iou"]))<1e-10,"Wrong click reduction")
        scores[arm]=table
    base=scores["E0"]
    ids=sorted(base)
    g={i:base[i]["group"] for i in ids}
    check(len(set(g.values()))==(37 if pets else 100), "Panel grouping changed")
    if pets:
        check({r["image_id"]:r["class_id"] for r in rows(out/"pet_manifest.csv")}==g,
              "Unexpected external sample")
        check(all(list(g.values()).count(gg)==3 for gg in set(g.values())),"Unequal breed counts")
    diffs={}
    for arm,table in scores.items():
        check(table.keys()==base.keys(), "Unmatched images")
        check(all(table[i][c]==base[i][c] for i in ids for c in ("box","clicks","group","device")),
              "Mismatched click locations, boxes or device")
        if not pets:
            if arm in ("E0","E4","loose"):
                tag=dict(E0="E0",E4="E4_sealed",loose="E4_loose")[arm]
                source=ROOT/f"exports/opt_suite_20261211/stage1_wise_ft/{tag}_per_sample.csv"
            else:
                source=runs/arm/"val_epoch_3_per_sample.csv"
            ref={(r["image_id"],r["condition"]):float(r["iou"]) for r in rows(source) if r["dataset"]=="COCO"}
            diffs[arm]={}
            for metric,tag in (("box_iou","jitter"),("point_iou","point1")):
                changes=[abs(float(table[i][metric])-ref[i,tag]) for i in ids]
                info=dict(n=len(changes),mean_abs_pp=100*np.mean(changes),max_abs_pp=100*max(changes),
                          largest_image=ids[int(np.argmax(changes))],
                          over_one_pp=[i for i,v in zip(ids,changes) if v>0.01])
                diffs[arm][tag]=info
                check(info["mean_abs_pp"]<0.1,f"Archive inconsistency {arm}/{tag}: {info}")
    check(all(0<=float(r["gate_score"])<=1 for r in base.values()),"Invalid gate probability")
    wrong=[i for i in ids if float(base[i]["gate_score"])>=0.5]
    if not pets:
        recorded={r["image_id"] for r in rows(OUT.parent/"routing_case.csv")}
        check(set(wrong)==recorded=={"457262"}, f"Routing differs from archive {wrong}")
    scores["gate"]={i:dict(scores["loose" if i in wrong else "E0"][i],model="gate",gate_score=base[i]["gate_score"]) for i in ids}
    agg=[]; pairs=[]
    for arm,table in scores.items():
        agg.append(dict(dataset=dataset,arm=arm,n=n,groups=len(set(g.values())),
                        **{k:100*np.mean([float(r[k]) for r in table.values()]) for k in METRICS}))
    for a,b in (("E4","E0"),("mixed","boxes"),("dual","mask"),("mixed","E0"),("gate","E0")):
        for k in METRICS:
            x,y=[{(i,""):100*float(scores[arm][i][k]) for i in ids} for arm in (a,b)]
            pairs.append(dict(dataset=dataset,arm=a,control=b,metric=k,**compare(x,y,g)))
    return (agg,pairs,[r for table in scores.values() for r in table.values()],
            dict(n=n,misrouted=wrong,count=len(wrong),reload_differences=diffs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--input",type=Path,default=RUNS.parent/"natural_eval/full")
    a=p.parse_args()
    summary=[]; pairs=[]; samples=[]; report={}
    for ds in ("COCO","Pet"):
        s,pair,sample,log=panel(a.input,ds,a.runs,a.out)
        summary.extend(s); pairs.extend(pair); samples.extend(sample)
        report[ds]=log
    save(a.out/"natural_summary.csv",summary)
    save(a.out/"natural_contrasts.csv",pairs)
    save(a.out/"natural_samples.csv",samples)
    dump(a.out/"natural_audit.json",report)
    for r in summary:
        print(r["dataset"], r["arm"], *[f"{r[k]:.3f}" for k in METRICS])
    print(report)
