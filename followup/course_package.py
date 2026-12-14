"""Recreate the evidence and submission bundles without mutating earlier reports or runs."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
from shutil import copyfile
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from course_queue import ROOT, OLD, RUNS, SEEDS, ARMS, fingerprint, locate, load

EX = ROOT/"exports"
FINAL = EX/"课程最终版"
MAT = FINAL/"复现材料"
ST = EX/"期末提交/补充统计"
NEW = ST/"新一轮对照"
OPT = EX/"opt_suite_20261211"
SRC = MAT/"正式与历史对照"
OUT = MAT/"末轮复验"
WEIGHT = "1a1fbebfcb585880e7106e7206d015f33656a74ae56edfed0eadbf77a321146c"
CHECK = ROOT/"followup/check_course_tables.py"


def require(value, why):
    if not value:
        raise ValueError(why)


def zipped(target, members):
    temp=target.with_suffix(".building")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5,strict_timestamps=False) as z:
        for name,path in sorted(members.items()):
            require(path.is_file() and ".." not in Path(name).parts and not Path(name).is_absolute(),name)
            z.write(path,name)
    with ZipFile(temp) as z:
        require(z.testzip() is None and set(z.namelist())==set(members),target)
        for name,path in members.items():
            with z.open(name) as stream:
                require(hashlib.file_digest(stream,"sha256").hexdigest()==fingerprint(path),name)
    temp.replace(target)


def evidence():
    SRC.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with ZipFile(ROOT/"assets/B_handoff_E4_replay_v20261130.zip") as src:
        raw=src.read("weights/E4_replay_epoch3.pt")
        require(hashlib.sha256(raw).hexdigest()==WEIGHT,"E4 changed")
        (MAT/"E4_replay_epoch3.pt").write_bytes(raw)
        formal=src.read("results/comparison.csv").decode("utf-8-sig")
        table=list(csv.reader(io.StringIO(formal.replace("\r\r\n","\n"))))
        require(len(table)==17,"Official comparison length")
        with (SRC/"official.csv").open("w",encoding="utf-8-sig",newline="") as f:
            csv.writer(f).writerows(table)
    copyfile(CHECK,MAT/CHECK.name)
    copyfile(ROOT/"followup/course_plan.md",OUT/"实验设计.md")
    for path in [EX/"SAM_最后一轮验证_20261130/息肉验证总表.csv",
                 EX/"SAM_最后一轮验证_20261130/多框试验_metrics.csv",
                 ST/"paired_stats.csv", ST/"五模型验证复核.csv", ST/"左上孤点复核.csv",
                 OPT/"stage1_wise_ft/E3_per_sample.csv",
                 OPT/"stage5_ood_and_figures/ood_per_sample.csv",
                 EX/"SAM_前景补偿实验_20261207/门槛对照/paired.csv",
                 EX/"单模型补充分析_20261213/汇总.csv", EX/"单模型补充分析_20261213/逐图复核.csv"]:
        copyfile(path,SRC/("阈值对照.csv" if path.name=="paired.csv" else path.name))
    historical={}
    def collect(path):
        historical[path.relative_to(EX).as_posix()]=path
    for folder in (NEW,OPT/"stage1_wise_ft",OPT/"stage3_distill",OPT/"stage4_conv_lora",
                   EX/"SAM_E4最后一轮_20261202/validation",EX/"SAM_前景补偿实验_20261207/云端记录/validation_42",
                   EX/"SAM_前景补偿实验_20261207/门槛对照",EX/"SAM_最后一轮验证_20261130/metrics"):
        for path in folder.rglob("*.csv"):
            collect(path)
    for path in (ST/"routing_case.csv", ST/"提示框覆盖.csv", NEW/"primary.json",
                 NEW/"audit.json", OPT/"stage2_domain_moe/summary.json",
                 EX/"SAM_前景补偿实验_20261207/门槛对照/summary.json"):
        collect(path)
    zipped(SRC/"历史逐图记录.zip",historical)

    source={}
    def include(path):
        source[path.relative_to(ROOT).as_posix()]=path
    for folder in (ROOT/"sam_polyp",ROOT/"followup/prepare",ROOT/"followup/conv",
                   ROOT/"followup/pets",ROOT/"opt_suite_20261211"):
        for path in folder.rglob("*.py"):
            include(path)
    for path in (ROOT/"followup").glob("course_*.py"):
        if path.name!="course_package.py":
            include(path)
    for path in [ROOT/"followup/train_replay.py",ROOT/"followup/analyze.py",ROOT/"followup/course_plan.md",
                 ROOT/"ops/e4_loose_prompts.py", ROOT/"followup/prepare/SHA256SUMS.txt",
                 ROOT/"followup/prepare/sources/coco_formal_test_ids.json",
                 ROOT/"followup/prepare/README.md",ST/"check_e4.py",ST/"提示框覆盖.csv",ST/"左上孤点复核.csv",
                 EX/"eLearning_阶段交接_20261129/splits/manifest.csv",
                 OPT/"stage1_wise_ft/E3_per_sample.csv",NEW/"pet_manifest.csv",NEW/"polyp_click_samples.csv",
                 NEW/"natural_samples.csv",EX/"单模型补充分析_20261213/recheck.py"]:
        include(path)
    zipped(MAT/"复跑源码.zip",source)


def record_runs():
    audit=load(OUT/"audit.json")
    require(audit["all_verified"] and not audit["errors"],"Training audit errors")
    results=load(OUT/"tables.json")
    require(results["preview"] is False,"Results not final")
    keys={"polyp":"K_box","edge":"K_edge","wide":"K_wide30","polyp_point":"K_point",
          "object":"C_box","small":"C_small","point":"C_point"}
    checked=0
    for group,series in audit["comparisons"].items():
        for key,expected in series.items():
            r,=(r for r in results["contrasts"] if r["metric"]==keys[key]
                and r["arm"]+"-"+r["control"]==group)
            require(abs(r["delta_pp"]-expected["mean_pp"])<1e-8 and
                    abs(r["sd_pp"]-expected["sd_pp"])<1e-8, (group,key))
            checked+=1
    require(checked==28,"Missing paired audits")
    logs,models={},{}
    for seed in SEEDS:
        for arm in ARMS:
            folder=locate(seed,arm)
            name=f"{seed}/{arm}/"
            for file in ("config.json","history.json","completed.json",
                         *(f"train_{ep}.csv" for ep in range(1,4)),
                         *(f"val_epoch_{ep}_per_sample.csv" for ep in range(1,4))):
                logs[name+file]=folder/file
            models[name+"epoch_3.pt"]=folder/"epoch_3.pt"
    for path in (RUNS/"probes").glob("*.json"):
        logs["probes/"+path.name]=path
    zipped(OUT/"训练和逐轮验证记录.zip",logs)
    models["audit.json"]=OUT/"audit.json"
    models["训练和逐轮验证记录.zip"]=OUT/"训练和逐轮验证记录.zip"
    zipped(ROOT/"assets/SAM_四种回放三组种子_末轮权重.zip",models)
    subprocess.run([sys.executable,"-B","-X","utf8",str(MAT/CHECK.name)],check=True)


def finish():
    core={name:FINAL/name for name in ("课堂展示.pptx","实验报告.pdf","五分钟讲稿.md")}
    require(all(p.is_file() and p.stat().st_size>1000 for p in core.values()), "Missing final documents")
    with ZipFile(core["课堂展示.pptx"]) as z:
        require(z.testzip() is None, "PPTX integrity")
    checkfiles=[p for p in MAT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt"]
    require(all(not p.name.startswith(("~",".")) and p.suffix.lower() not in
                (".pyc",".bak",".tmp",".log",".part") for p in checkfiles), "Unexpected files")
    require((MAT/"使用说明.md").exists() and (OUT/"audit.json").exists(),"Incomplete materials")
    sums="".join(f"{fingerprint(p)}  {p.relative_to(MAT).as_posix()}\n" for p in sorted(checkfiles))
    (MAT/"SHA256SUMS.txt").write_text(sums,encoding="utf-8")
    require((FINAL/"实验全记录.md").is_file(),"Missing experiment map")
    zipped(EX/"SAM息肉分割_课堂最终版.zip",core)
    extras={p.relative_to(FINAL).as_posix():p for p in MAT.rglob("*") if p.is_file()}
    zipped(EX/"SAM息肉分割_课程最终版.zip",{**core,**extras,"实验全记录.md":FINAL/"实验全记录.md"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("evidence","record","finish","all"))
    a=p.parse_args()
    for step,fn in (("evidence",evidence),("record",record_runs),("finish",finish)):
        if a.step in ("all",step):
            fn()
            print(step,"OK")
