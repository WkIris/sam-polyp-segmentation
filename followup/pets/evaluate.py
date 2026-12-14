"""Evaluate four single-click locations and a fixed box on natural-image probes, no adaptation."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "followup"), str(ROOT / "opt_suite_20261211")]
from analyze import RUNS, OUT, rows, json_data, save, check
from conv.train import check_vendor, inputs, digest, BASE
from sam_polyp.evaluate import load_for_inference
from run_stage2_domain_moe import DomainGateMLP, pool_descriptor
import common

PETS = ROOT / ".sam-work/followup_1212/pets/selected"
FROZEN = ROOT / "exports/opt_suite_20261211/stage2_domain_moe"
ARMS = ("E0", "E4", "loose", "boxes", "mixed", "mask", "dual")


def points(fg, domain, image_id):
    y,x = np.unravel_index(np.argmax(distance_transform_edt(fg)),fg.shape)
    ys,xs = np.nonzero(fg)
    key = f"fixed-positive-v1:20261213:{domain}:{image_id}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    idx = rng.sample(range(len(ys)),3)
    clicks = [(int(x), int(y))] + [(int(xs[i]), int(ys[i])) for i in idx]
    check(all(fg[b,a] for a,b in clicks), "A point lies outside its target")
    return clicks


def sample(args, dataset, meta):
    if dataset in {"COCO","Kvasir"}:
        image,fg = common.load_pixels(args.project, meta)
        valid=np.ones_like(fg)
        box=meta["boxes"]["jitter"]
    else:
        from evaluate_sam import make_boxes
        stem=meta["image_id"]
        check(Path(stem).name==stem and all(c.isalnum() or c=="_" for c in stem), "Invalid stem")
        ip,mp=args.pet_images/"images"/(stem+".jpg"),args.pet_images/"trimaps"/(stem+".png")
        check(digest(ip)==meta["image_sha256"] and digest(mp)==meta["mask_sha256"], "Pet files changed")
        with Image.open(ip) as img:
            image=img.convert("RGB")
        with Image.open(mp) as img:
            mask=np.asarray(img)
        check(mask.ndim==2 and np.all(np.isin(mask,[1,2,3])), "Unrecognized trimap")
        fg,valid=mask==1,mask!=3
        box=make_boxes(fg,stem)["jitter"]
    check(fg.any() and fg.shape==(image.height,image.width), "Missing foreground or dimension mismatch")
    return np.asarray(image),fg,valid,box,points(fg,dataset,meta["image_id"])


def model_input(a, arm, hashes):
    if arm=="E0":
        return None
    if arm=="E4":
        path,sha=a.project/"reference/E4_replay_epoch3.pt",hashes["sealed_e4"]["sha256"]
    elif arm=="loose":
        path,sha=a.loose,hashes["loose"]["sha256"]
    else:
        done=json_data(a.runs/arm/"completed.json")
        check(not done["smoke"] and done["arm"]==arm and done["epochs"]==3, "Need a complete full-length arm")
        path,sha=a.runs/arm/"epoch_3.pt",done["final"]["weight_hash"]
    check(digest(path)==sha, "Unexpected model weights")
    return path


@torch.inference_mode()
def evaluate(a, predictor, arm, gate, dataset, records):
    table=[]
    for i,meta in enumerate(records,1):
        rgb,fg,valid,box,clicks=sample(a,dataset,meta)
        predictor.set_image(rgb)
        row=dict(model=arm, dataset=dataset, image_id=str(meta["image_id"]),
                 group=str(meta["class_id"] if dataset=="Pet" else meta["image_id"]),
                 box=json.dumps(box), clicks=json.dumps(clicks),
                 gate_score="", device=a.device)
        if arm=="E0":
            x=pool_descriptor(predictor.get_image_embedding()).unsqueeze(0)
            row["gate_score"]=float(torch.sigmoid(gate(x)).item())
        prompts={"box_iou":dict(box=np.asarray(box,dtype=np.float32))}
        for tag,pt in zip(("point_iou","rand1","rand2","rand3"),clicks):
            prompts[tag]=dict(point_coords=np.array([pt],dtype=np.float32),
                              point_labels=np.array([1],dtype=np.int32))
        for tag,prompt in prompts.items():
            pred=predictor.predict(**prompt,multimask_output=False)[0][0].astype(bool)
            dice,iou=common.dice_iou(pred & valid,fg)
            if dataset=="Kvasir":
                row[tag.replace("_iou","_dice")]=dice
            else:
                row[tag]=iou
        row["random_dice" if dataset=="Kvasir" else "random_iou"]=sum(row[k] for k in ("rand1","rand2","rand3"))/3
        predictor.reset_image()
        table.append(row)
        if i%25==0 or i==len(records):
            print(arm,dataset,i,len(records),flush=True)
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--project",type=Path,default=ROOT/".sam-work/e4_final_round_20261202/project")
    p.add_argument("--vendor",type=Path,default=ROOT/".work/upstream-sam-6fdee8f")
    p.add_argument("--base",type=Path,default=ROOT/"exports/sam_vit_b_01ec64.pth")
    p.add_argument("--loose",type=Path,default=ROOT/"exports/SAM_E4最后一轮_20261202/loose/epoch_3.pt")
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--pet-images",type=Path,default=PETS)
    p.add_argument("--manifest",type=Path,default=OUT/"pet_manifest.csv")
    p.add_argument("--out",type=Path,default=RUNS.parent/"natural_eval")
    p.add_argument("--datasets",nargs="+",choices=["COCO","Pet","Kvasir"],default=["COCO","Pet","Kvasir"])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    check_vendor(a.vendor)
    sys.path.insert(0,str(a.project/"baseline"))
    from segment_anything import SamPredictor
    common.setup_determinism()
    check(digest(a.base)==BASE, "SAM base changed")
    hashes=json_data(OUT.parent/"独立审计/audit.json")["weights"]
    device=torch.device(a.device)
    samples={}
    if "COCO" in a.datasets or "Kvasir" in a.datasets:
        samples.update({ds:batch for ds,batch in inputs(a.project)[1] if ds in a.datasets})
    if "Pet" in a.datasets:
        manifest=a.manifest.read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(manifest).hexdigest()=="a5986167e91258b9dec0433b32c5cdf7a1859a0ae35466e2e62211f4a2a54601",
              "The fixed sample selection or duplicate screen changed")
        pet=list(rows(a.manifest))
        check(len(pet)==len({r["image_id"] for r in pet})==111, "Expected fixed pet panel")
        check(len({r["class_id"] for r in pet})==37, "Missing breeds")
        samples["Pet"]=pet
    folder=a.out/("smoke" if a.smoke else "full")
    folder.mkdir(parents=True,exist_ok=True)
    ckpt=FROZEN/"emb_gate.pt"
    check(digest(ckpt)==hashes["emb_gate"]["sha256"], "Wrong gate")
    data=torch.load(ckpt,map_location="cpu",weights_only=True)
    gate=DomainGateMLP(data["in_dim"],data["hidden_dim"]).eval().to(device)
    gate.load_state_dict(data["state_dict"])
    for arm in a.arms:
        path=model_input(a,arm,hashes)
        model=load_for_inference(a.base,path,device).eval()
        predictor=SamPredictor(model.sam)
        for ds,batch in samples.items():
            dest=folder/f"{arm}_{ds}.csv"
            if dest.exists():
                raise FileExistsError(f"Already exists {dest}")
            table=evaluate(a,predictor,arm,gate,ds,batch[:2] if a.smoke else batch)
            tmp=dest.with_suffix(".tmp")
            save(tmp,table)
            tmp.replace(dest)
        del predictor,model


if __name__=="__main__":
    main()
