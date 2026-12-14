"""Compare single-click transfer for the fixed E3 and all 12 replay runs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from course_queue import ROOT, SEEDS, ARMS, RUNS, OLD, locate, verify, load, fingerprint
from analyze import OUT, rows, check, save, dump
from conv.train import check_vendor, inputs, BASE
from sam_polyp.evaluate import load_for_inference
import common

MANIFEST = ROOT / "exports/eLearning_阶段交接_20261129/splits/manifest.csv"
E3_SHA = "8a73a44f71e370fb1c82af86b1a878ce2cd2c0dfa6bde9fa04d411d741358990"
SETS = ("Kvasir","COCO","Pet")
MODELS = ["E3"] + [f"{s}_{a}" for s in SEEDS for a in ARMS]


def fixed_inputs(args):
    raw = list(rows(OUT/"polyp_click_samples.csv")) + list(rows(OUT/"natural_samples.csv"))
    prompts = {(r["dataset"],r["image_id"]):r for r in raw if r["model"] == "boxes"}
    groups = {r["image_id"]:r["group_id"] for r in rows(MANIFEST) if r["split"]=="val"}
    manifest = OUT/"pet_manifest.csv"
    check(hashlib.sha256(manifest.read_bytes().replace(b"\r\n",b"\n")).hexdigest() ==
          "a5986167e91258b9dec0433b32c5cdf7a1859a0ae35466e2e62211f4a2a54601", "Pet selection differs")
    panels = dict(inputs(args.project)[1])
    panels["Pet"] = list(rows(manifest))
    check(len(prompts)==361 and [len(panels[d]) for d in SETS]==[150,100,111], "Panel size")
    for ds in SETS:
        for rec in panels[ds]:
            i = str(rec["image_id"])
            r = prompts[ds,i]
            if ds == "Kvasir":
                check(groups[i]==r["group"],i)
            if ds == "Pet":
                check(rec["class_id"]==r["group"],i)
            if ds != "Pet":
                check(json.loads(r["box"]) == rec["boxes"]["jitter"], "Box mismatch")
            rec["prompt"] = r
    return panels


def sample(args, ds, rec):
    if ds!="Pet":
        img,fg=common.load_pixels(args.project,rec)
        rgb=np.asarray(img)
        valid=np.ones_like(fg)
    else:
        stem=rec["image_id"]
        ip=args.pets/"images"/(stem+".jpg")
        mp=args.pets/"trimaps"/(stem+".png")
        check(fingerprint(ip)==rec["image_sha256"] and fingerprint(mp)==rec["mask_sha256"],stem)
        with Image.open(ip) as img:
            rgb=np.asarray(img.convert("RGB"))
        with Image.open(mp) as mask_img:
            mask=np.asarray(mask_img)
        fg,valid=mask==1,mask!=3
    r=rec["prompt"]
    pts=json.loads(r["clicks"])
    check(rgb.shape[:2]==fg.shape and len(pts)==4 and len(set(map(tuple,pts[1:])))==3, "Click count")
    check(all(0<=y<fg.shape[0] and 0<=x<fg.shape[1] and fg[y,x] for x,y in pts), r["image_id"])
    y,x=np.unravel_index(distance_transform_edt(fg).argmax(), fg.shape)
    check(pts[0]==[x,y],"Deepest coordinate mismatch")
    return rgb,fg,valid,pts


def weight_path(args, model):
    if model == "E3":
        path=args.project/"handoffs/20261129_A/outputs/E3/best.pt"
        check(fingerprint(path)==E3_SHA,"Wrong E3")
        return path
    seed,arm=model.split("_")
    run=locate(int(seed),arm,args.runs,args.old)
    verify(run,int(seed),arm)
    check(load(run/"config.json")["initial"]==E3_SHA,"Wrong E3 start")
    return run/"epoch_3.pt"


@torch.inference_mode()
def evaluate(args, predictor, model, ds, records):
    table=[]
    for j,rec in enumerate(records,1):
        rgb,fg,valid,pts=sample(args,ds,rec)
        predictor.set_image(rgb)
        r=rec["prompt"]
        line=dict(model=model,dataset=ds,image_id=r["image_id"],group=r["group"],
                  box=r["box"],clicks=r["clicks"],device=args.device)
        prompts={"box":dict(box=np.array(json.loads(r["box"]),dtype=np.float32))}
        for key,xy in zip(("deep","rand1","rand2","rand3"),pts):
            prompts[key]=dict(point_coords=np.array([xy],dtype=np.float32),
                              point_labels=np.array([1],dtype=np.int32))
        for key,prompt in prompts.items():
            pred=predictor.predict(**prompt,multimask_output=False)[0][0].astype(bool)
            dice,iou=common.dice_iou(pred & valid,fg)
            line[key]=dice if ds=="Kvasir" else iou
        table.append(line)
        predictor.reset_image()
        if j%25==0 or j==len(records):
            print(model,ds,j,len(records),flush=True)
    return table


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=ROOT/".sam-work/e4_final_round_20261202/project")
    p.add_argument("--vendor",type=Path,default=ROOT/".work/upstream-sam-6fdee8f")
    p.add_argument("--base",type=Path,default=ROOT/"exports/sam_vit_b_01ec64.pth")
    p.add_argument("--pets",type=Path,default=ROOT/".sam-work/followup_1212/pets/selected")
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--old",type=Path,default=OLD)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--datasets",nargs="+",choices=SETS,default=SETS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--check-inputs",action="store_true")
    args=p.parse_args()
    panels=fixed_inputs(args)
    if args.check_inputs:
        for ds in args.datasets:
            for rec in panels[ds]:
                sample(args,ds,rec)
            print(ds,len(panels[ds]),"OK")
        return
    check_vendor(args.vendor)
    from segment_anything import SamPredictor
    common.setup_determinism()
    check(fingerprint(args.base)==BASE,"Wrong SAM base")
    out=args.runs/("smoke_probes" if args.smoke else "probes")
    out.mkdir(exist_ok=True,parents=True)
    for model in args.models:
        path=weight_path(args,model)
        conf=dict(weights=fingerprint(path),script=fingerprint(Path(__file__)),device=args.device,
                  torch=str(torch.__version__),smoke=args.smoke,model=model)
        config=out/f"{model}.json"
        if config.exists():
            check(load(config)==conf,"Existing output comes from another configuration")
        else:
            dump(config,conf)
        todo=[d for d in args.datasets if not (out/f"{model}_{d}.csv").exists()]
        if not todo:
            continue
        net=load_for_inference(args.base,path,torch.device(args.device)).eval()
        predictor=SamPredictor(net.sam)
        for ds in todo:
            dest=out/f"{model}_{ds}.csv"
            batch=panels[ds][:2] if args.smoke else panels[ds]
            table=evaluate(args,predictor,model,ds,batch)
            tmp=dest.with_suffix(".tmp")
            save(tmp,table)
            tmp.replace(dest)
        del predictor,net


if __name__=="__main__":
    run()
