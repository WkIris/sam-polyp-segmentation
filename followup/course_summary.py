"""Aggregate paired validation scores, with training and sample variation kept separate."""
from pathlib import Path
import argparse
import json
import statistics as st
import numpy as np

from course_queue import ROOT, OLD, RUNS, ARMS, SEEDS, locate, load, verify, fingerprint
from analyze import OUT, check, compare, rows, save, dump


MANIFEST = ROOT/"exports/eLearning_阶段交接_20261129/splits/manifest.csv"
DEST = ROOT/"exports/课程最终版/复现材料/末轮复验"
MATCHES = (("boxes","normal"),("mixed","boxes"),("joint","mixed"),("joint","boxes"),
           ("mixed","E3"),("joint","E3"),("boxes","E3"))
METRICS = {
    "K_box":("Kvasir","jitter","dice"), "K_edge":("Kvasir","jitter","boundary_iou"),
    "K_wide15":("Kvasir","loose15","dice"), "K_wide30":("Kvasir","loose30","dice"),
    "K_point":("Kvasir","point1","dice"), "C_box":("COCO","jitter","iou"),
    "C_small":("COCO","jitter","iou"), "C_point":("COCO","point1","iou"),
}
EXPECTED = {"K":150,"C":100,"P":111}


def validation(source):
    table = list(rows(source))
    check(len(table)==1050, str(source))
    result = {}
    for tag,(ds,cond,key) in METRICS.items():
        group = [r for r in table if r["dataset"]==ds and r["condition"]==cond
                 and (tag!="C_small" or r["area_group"]=="small")]
        vals = {r["image_id"]:100*float(r[key]) for r in group}
        check(len(vals)==len(group)==(42 if tag=="C_small" else EXPECTED[tag[0]]),tag)
        check(all(0<=v<=100 for v in vals.values()),tag)
        result[tag] = vals
    return result


def average(data):
    return {k:st.mean(v.values()) for k,v in data.items()}


def paired_compare(left,right,groups):
    a,b = [{(k,""):v for k,v in vals.items()} for vals in (left,right)]
    return compare(a,b,groups)


def probe_results(run, key, ref, id_groups, original, output, checks, weight):
    folder = run/"probes"
    cfg = load(folder/f"{key}.json")
    check(cfg["model"]==key and cfg["device"]=="cuda" and not cfg["smoke"]
          and cfg["weights"]==weight and cfg["script"]==fingerprint(Path(__file__).with_name("course_probe.py")),
          f"Probe source mismatch {key}")
    for ds in ("Kvasir","COCO","Pet"):
        d = ds[0]
        table = list(rows(folder/f"{key}_{ds}.csv"))
        ids = {r["image_id"] for r in table}
        check(ids == set(ref[d+"_box"]) if d!="P" else ids==set(id_groups[d]),ds)
        check(len(ids)==len(table)==EXPECTED[d], ds)
        scores={}
        for r in table:
            i=r["image_id"]
            anchor=original[ds,i]
            check((r["dataset"],r["model"],r["device"])==(ds,key,"cuda"),i)
            check(all(r[k]==anchor[k] for k in ("clicks","group")) and
                  id_groups[d][i]==r["group"],"Changed samples or prompts")
            # The raw probe CSV uses 'box' for the numeric score. Recover the fixed
            # input coordinates from the exact prompt table used by fixed_inputs().
            check(anchor["box"] == original["mixed-"+ds,i]["box"], "Reference boxes differ")
            x0, y0, x1, y1 = json.loads(anchor["box"])
            check(0 <= x0 < x1 and 0 <= y0 < y1, "Invalid reference box")
            r["box_xy"] = anchor["box"]
            vals = [float(r[f"rand{p}"]) for p in (1,2,3)]
            scores[i]=dict(box=float(r["box"]),point=float(r["deep"]),random=st.mean(vals),
                           minimum=min(vals),span=max(vals)-min(vals))
            check(all(0<=s<=1 for s in vals+list(scores[i].values())),i)
            if weight in ("e122b4af899d3f3cf23026ff9541dee72c907029057017a7eec8186b89a948ae",
                          "d970fa058832c27d8769b1bcdacff1016e64233192d5954fece777a09268a670"):
                archived=original[ds,i] if key=="42_boxes" else original["mixed-"+ds,i]
                check(all(abs(float(archived[f"rand{p}"])-v)<1e-9 for p,v in enumerate(vals,1)),
                      f"Archived random click differs on {ds}/{i}")
            output.append(r)
        for name in ("box","point","random","minimum","span"):
            tag = d+"_"+name
            vals={i:100*q[name] for i,q in scores.items()}
            if tag in ref:
                diffs = [abs(ref[tag][i]-v) for i,v in vals.items()]
                check(st.mean(diffs)<(0.1 if key=="E3" else 1e-8),f"Reload deviation in {key}/{tag}")
                checks.append(dict(model=key,metric=tag,n=len(diffs),mean_pp=st.mean(diffs),max_pp=max(diffs)))
            else:
                ref[tag]=vals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--old",type=Path,default=OLD)
    p.add_argument("--preview",action="store_true",help="Only completed training arms, omit reloaded probes")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    out=a.out or (a.runs/"preview" if a.preview else DEST)
    out.mkdir(parents=True,exist_ok=True)
    e3 = validation(ROOT/"exports/opt_suite_20261211/stage1_wise_ft/E3_per_sample.csv")
    original={}
    for name in ("polyp_click_samples.csv","natural_samples.csv"):
        for r in rows(OUT/name):
            if r["model"] in ("boxes","mixed"):
                original[("" if r["model"]=="boxes" else "mixed-")+r["dataset"],r["image_id"]]=r
    id_groups={"K":{r["image_id"]:r["group_id"] for r in rows(MANIFEST) if r["split"]=="val"},
               "C":{i:i for i in e3["C_box"]},
               "P":{r["image_id"]:r["class_id"] for r in rows(OUT/"pet_manifest.csv")}}
    check([len(set(id_groups[d].values())) for d in "KCP"]==[146,100,37],"Sample groups")
    probe_rows, reloads, history, final, panels, weights, score_rows = [],[],[],[],{},set(),[]
    if not a.preview:
        probe_results(a.runs,"E3",e3,id_groups,original,probe_rows,reloads,
                      "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990")
    for s in SEEDS:
        panels[s,"E3"]=e3
        for arm in ARMS:
            folder=locate(s,arm,a.runs,a.old)
            if a.preview and not (folder/"completed.json").is_file():
                continue
            verify(folder,s,arm)
            config=load(folder/"config.json")
            check(config["initial"]=="8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990",arm)
            records=load(folder/"history.json")
            check(len(records)==3,arm)
            for ep,rec in enumerate(records,1):
                ref=validation(folder/f"val_epoch_{ep}_per_sample.csv")
                check(rec["epoch"]==ep and rec["frozen_ok"],"Unfrozen weights or wrong epoch")
                history.append(dict(seed=s,arm=arm,epoch=ep,seconds=rec["train_seconds"],
                                    peak_gib=rec["peak_gib"],**average(ref)))
            weights.add(rec["weight_hash"])
            if not a.preview:
                probe_results(a.runs,f"{s}_{arm}",ref,id_groups,original,probe_rows,reloads,rec["weight_hash"])
            panels[s,arm]=ref
            final.append(dict(seed=s,arm=arm,**average(ref),
                              train_minutes=sum(t["train_seconds"] for t in records)/60,
                              peak_gib=max(t["peak_gib"] for t in records)))
            score_rows.extend(dict(seed=s,arm=arm,**r) for r in rows(folder/"val_epoch_3_per_sample.csv"))
    check(len(final)==len(weights)>0, "Missing or duplicated final weights")
    save(out/"seeds.csv",final)
    save(out/"epochs.csv",history)
    save(out/"validation.csv",score_rows)
    if not a.preview:
        check(len(final)==12 and len(probe_rows)==13*361 and len(reloads)==52,"Run counts")
        save(out/"clicks.csv",probe_rows)
        save(out/"reloads.csv",reloads)
    arrays={}
    for arm in ARMS:
        xs=[r for r in final if r["arm"]==arm]
        if xs:
            arrays[arm]={k:dict(mean=st.mean(v),sd=st.stdev(v) if len(v)>1 else None,values=v)
                         for k in final[0] if k not in ("seed","arm") for v in [[x[k] for x in xs]]}
    wide=[]
    for arm,metrics in arrays.items():
        for k,record in metrics.items():
            wide.append(dict(arm=arm,metric=k,mean=record["mean"],sd=record["sd"],
                             **{f"s{s}":next((r[k] for r in final if r["arm"]==arm and r["seed"]==s),None)
                                for s in SEEDS}))
    save(out/"mean_sd.csv",wide)
    deltas=[]
    for left,right in MATCHES:
        available=[s for s in SEEDS if (s,left) in panels and (s,right) in panels]
        if not available:
            continue
        for k in e3:
            aggregated=[]
            for arm in (left,right):
                maps=[panels[s,arm][k] for s in available]
                check(all(set(x)==set(maps[0]) for x in maps), k)
                aggregated.append({i:st.mean(x[i] for x in maps) for i in maps[0]})
            v={s:st.mean(panels[s,left][k].values())-st.mean(panels[s,right][k].values())
               for s in available}
            paired=paired_compare(*aggregated,id_groups[k[0]])
            check(abs(st.mean(v.values())-paired["delta_pp"])<1e-8,"Unpaired aggregation")
            deltas.append(dict(arm=left,control=right,metric=k,seed_count=len(v),
                               **{f"s{s}":v.get(s) for s in SEEDS},
                               sd_pp=st.stdev(v.values()) if len(v)>1 else None,**paired))
    save(out/"contrasts.csv",deltas)
    dump(out/"tables.json",dict(preview=a.preview,E3=average(e3),arms=arrays,
                                seeds=final,contrasts=deltas))
    print("E3", {k:round(v,3) for k,v in average(e3).items()})
    for arm,record in arrays.items():
        print(arm,{k:round(v["mean"],3) for k,v in record.items()})
    print("training runs",len(final),"epochs",len(history),"validation rows",len(score_rows),
          "probe images",len(probe_rows),"comparisons",len(deltas))


if __name__=="__main__":
    main()
