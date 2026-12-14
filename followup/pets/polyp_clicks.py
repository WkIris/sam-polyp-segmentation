"""Exploratory cross-domain click transfer. Added after observing Kvasir point1 in the mixed arm."""
from pathlib import Path
import sys
import argparse
import statistics
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"followup"))
from analyze import OUT, RUNS, rows, dump, check, save, compare
from pets.compare import ARMS


def analyze_heldout_prompts(folder, runs, out):
    groups = {r["image_id"]:r["group_id"] for r in rows(ROOT/"exports/eLearning_阶段交接_20261129/splits/manifest.csv")
              if r["split"]=="val"}
    check(len(groups)==150 and len(set(groups.values()))==146, "Unexpected groups")
    panels={}
    keys=("box_dice","point_dice","random_dice")
    audit={}
    result=[]
    for arm in ARMS:
        records = list(rows(folder/f"{arm}_Kvasir.csv"))
        table = {r["image_id"]:r for r in records}
        check(len(records)==150 and table.keys()==groups.keys(),"Invalid validation population")
        panels[arm] = table
        for i,r in table.items():
            check(r["dataset"]=="Kvasir" and r["model"]==arm,"Wrong dataset or weights")
            check(all(0<=float(r[k])<=1 for k in (*keys,"rand1","rand2","rand3")), "Invalid score")
            check(all(r[k]==panels["E0"][i][k] for k in ("device","box","clicks")),"Prompt mismatch")
            check(abs(float(r["random_dice"])-statistics.mean(float(r[f"rand{j}"]) for j in (1,2,3)))<1e-10,
                  "Random point reduction")
            click=json.loads(r["clicks"])
            check(len(click)==4 and len({tuple(c) for c in click[1:]})==3,"Wrong click count")
            r["group"]=groups[i]
        if arm in ("E0","E4","loose"):
            tag=dict(E0="E0",E4="E4_sealed",loose="E4_loose")[arm]
            source=ROOT/f"exports/opt_suite_20261211/stage1_wise_ft/{tag}_per_sample.csv"
        else:
            source=runs/arm/"val_epoch_3_per_sample.csv"
        refs={(r["image_id"],r["condition"]):float(r["dice"]) for r in rows(source) if r["dataset"]=="Kvasir"}
        audit[arm]={}
        for key,tag in zip(keys[:2],("jitter","point1")):
            delta={i:100*abs(float(r[key])-refs[(i,tag)]) for i,r in table.items()}
            audit[arm][tag]=dict(mean_abs_pp=statistics.mean(delta.values()),max_abs_pp=max(delta.values()),
                                 largest_image=max(delta,key=delta.get),over_one_pp=[i for i,v in delta.items() if v>1])
            check(audit[arm][tag]["mean_abs_pp"]<0.1,f"Reload mismatch {arm}: {audit[arm][tag]}")
        result.append(dict(arm=arm, **{k:100*statistics.mean(float(r[k]) for r in records) for k in keys}))
    check(all(0.5<=float(r["gate_score"])<=1 for r in panels["E0"].values()),"Check changed routing")
    paired=[]
    for a,b in (("mixed","boxes"),("dual","mask"),("E4","E0"),("mixed","E0")):
        for k in keys:
            x,y=[{(i,""):float(r[k])*100 for i,r in panels[arm].items()} for arm in (a,b)]
            paired.append(dict(arm=a,control=b,metric=k,**compare(x,y,groups)))
    save(out/"polyp_click_samples.csv",[r for table in panels.values() for r in table.values()])
    save(out/"polyp_click_summary.csv",result)
    save(out/"polyp_click_contrasts.csv",paired)
    dump(out/"polyp_click_audit.json",audit)
    for r in result:
        print(r["arm"],*[f"{r[k]:.4f}" for k in keys])
    print("Reload tolerance flags:",[(arm,k,rec["over_one_pp"]) for arm,d in audit.items()
                                      for k,rec in d.items() if rec["over_one_pp"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=RUNS.parent/"natural_eval/full")
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    analyze_heldout_prompts(args.input,args.runs,args.out)
