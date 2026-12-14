"""Secondary comparison of the archived PatchGate with EmbGate on the fixed panels, no fitting."""
import argparse
from pathlib import Path
from evaluate import (ROOT,PETS,BASE,FROZEN,OUT,digest,rows,json_data,check,save,inputs,check_vendor,
                      DomainGateMLP,load_for_inference,pool_descriptor,torch,common,np,Image)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=ROOT/".sam-work/e4_final_round_20261202/project")
    p.add_argument("--vendor",type=Path,default=ROOT/".work/upstream-sam-6fdee8f")
    p.add_argument("--base",type=Path,default=ROOT/"exports/sam_vit_b_01ec64.pth")
    p.add_argument("--pet-images",type=Path,default=PETS)
    p.add_argument("--manifest",type=Path,default=OUT/"pet_manifest.csv")
    p.add_argument("--scores",type=Path,default=ROOT/".sam-work/followup_1212/natural_eval/full")
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    check_vendor(a.vendor)
    from segment_anything.utils.transforms import ResizeLongestSide
    common.setup_determinism()
    device=torch.device("cpu")
    torch.set_num_threads(3)
    check(digest(a.base)==BASE, "Wrong SAM")
    path=FROZEN/"patch_gate.pt"
    hashes=json_data(OUT.parent/"独立审计/audit.json")["weights"]
    check(digest(path)==hashes["patch_gate"]["sha256"],"Changed patch gate")
    cfg=torch.load(path,map_location="cpu",weights_only=True)
    gate=DomainGateMLP(cfg["in_dim"],cfg["hidden_dim"]).eval()
    gate.load_state_dict(cfg["state_dict"])
    model=load_for_inference(a.base,None,device).eval().sam
    resize=ResizeLongestSide(model.image_encoder.img_size)
    items=[]
    all_panels=inputs(a.project)[1]+[("Pet",list(rows(a.manifest)))]
    for ds,samples in all_panels:
        scores={r["image_id"]:float(r["gate_score"]) for r in rows(a.scores/f"E0_{ds}.csv")}
        check(scores.keys()=={str(r["image_id"]) for r in samples}, "Image population changed")
        tot=0
        for r in samples:
            id_=str(r["image_id"])
            if ds=="Pet":
                ip=a.pet_images/"images"/(id_+".jpg")
                check(digest(ip)==r["image_sha256"],"Pet source mismatch")
            else:
                ip=a.project/r["image_path"]
            with Image.open(ip) as im:
                rgb=np.asarray(im.convert("RGB"))
            resized=np.array(resize.apply_image(rgb),copy=True)
            pix=model.preprocess(torch.from_numpy(resized).permute(2,0,1).contiguous()).unsqueeze(0)
            patch=model.image_encoder.patch_embed(pix)
            pooled=pool_descriptor(patch.permute(0,3,1,2).float()).unsqueeze(0)
            val=float(torch.sigmoid(gate(pooled)).item())
            hit=(val>=0.5)==(ds=="Kvasir")
            tot+=int(hit)
            items.append(dict(dataset=ds,image_id=id_,patch_score=val,embedding_score=scores[id_],
                              patch_correct=int(hit),embedding_correct=int((scores[id_]>=0.5)==(ds=="Kvasir"))))
        print(ds,tot,"/",len(samples),flush=True)
        if ds!="Pet":
            check(tot=={"Kvasir":150,"COCO":99}[ds],"Check routing mismatch vs. original run")
    check(len(items)==361,"Incomplete")
    save(a.out/"routing_comparison.csv",items)


if __name__=="__main__":
    main()
