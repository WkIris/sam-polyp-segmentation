"""Matched 5x700 Conv-LoRA ablation. Only the spatial Q/V residual is switched."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

import numpy as np
import PIL
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'opt_suite_20261211')]
import common as metrics
from run_stage4_conv_lora import ConvLoRAQKV
from sam_polyp.model import PolypSAM
from sam_polyp.train import segmentation_loss
from ops.e4_loose_prompts import stress_boxes

REV = '6fdee8f2727f4506cfbbe553e23b895e27956588'
BASE = 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
SAM_PY = '41a3e1aaa55d08f22927db945c9dd56633f0d1ebeec1da03f2bea045b94d408d'
PIXELS = '75251bf3835e9d61af39379c0c3c8b5a942c75784f2ef223bf7e523aeb8afc39'
FROZEN = {
    'splits/train.txt':'be1b2e75e329a58ed9084b446f5a1ee8dd78ae63ab7eccc8515d2c85d283e8e3',
    'splits/val.txt':'bc235a15ecd4ec056407d2d244b96e25f5ef50ade7c062755f8954798527d4f3',
    'prompts/val_boxes_v1.json':'eb21232d591deeed5c8a0ed632eb8699b9abab5719dcadecc3363158c27d0970',
    'data/COCO-mini-v1/val.json':'325806ca4a4f6c59551e74c73990c56fa34c20f658542612a4dde09be0b65d46',
}
STEPS = 3500


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, data, writer=metrics.write_json):
    tmp = path.with_name(path.name + '.part')
    if path.suffix == '.pt':
        torch.save(data, tmp)
    else:
        writer(tmp, data)
    os.replace(tmp, path)


def check_vendor(vendor):
    h = hashlib.sha256()
    paths = (vendor / 'segment_anything').rglob('*.py')
    for path in sorted(paths, key=lambda p:p.relative_to(vendor).as_posix()):
        relative = path.relative_to(vendor).as_posix().encode()
        content = path.read_text(encoding='utf-8-sig').encode()
        h.update(relative + b'\0' + hashlib.sha256(content).digest())
    check(h.hexdigest()==SAM_PY, f'Expected pinned SAM {REV} at {vendor}')
    sys.path.insert(0, str(vendor))
    import segment_anything
    check(Path(segment_anything.__file__).resolve().parent == (vendor/'segment_anything').resolve(),
          'Another SAM is already loaded')


def inputs(root):
    # Explicit allow-list. Never call the historical loader, which also touched held-out ID lists.
    manifests = {}
    for rel, expected in FROZEN.items():
        text = (root/rel).read_text(encoding='utf-8-sig')
        check(hashlib.sha256(text.encode()).hexdigest()==expected, 'Manifest changed: '+rel)
        manifests[rel] = text
    def krow(name):
        return dict(image_id=Path(name).stem, instance_id='', image_path=f'data/Kvasir-SEG/images/{name}',
                    mask_path=f'data/Kvasir-SEG/masks/{name}')
    train = [krow(n) for n in manifests['splits/train.txt'].splitlines()]
    val = json.loads(manifests['prompts/val_boxes_v1.json'])['samples']
    check([v['filename']for v in val]==manifests['splits/val.txt'].splitlines(), 'Val rows changed')
    kval = [dict(krow(v['filename']), boxes=v['boxes']) for v in val]
    coco = [dict(r, instance_id=r['annotation_id']) for r in json.loads(
        manifests['data/COCO-mini-v1/val.json'])['samples']]
    check((len(train),len(kval),len(coco))==(700,150,100), 'Invalid counts')
    check(len({r['image_id']for r in train+kval})==850, 'Duplicated Kvasir ID')
    check(len({r['image_id']for r in coco})==100, 'Duplicated COCO ID')
    h = hashlib.sha256()
    for r in train+kval+coco:
        for field in ('image_path','mask_path'):
            rel = r[field]
            h.update(rel.encode()+b'\0'+bytes.fromhex(digest(root/rel)))
    check(h.hexdigest()==PIXELS, 'Image or mask content changed')
    return train,[('Kvasir',kval),('COCO',coco)]


def training_box(truth, image_id, seed, epoch):
    # Same half-open box, seeded jitter, clipping and fallback as B's make_boxes.
    h,w = truth.shape
    ys,xs = np.where(truth)
    x,y,r,b = float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)
    exact = [x,y,r,b]
    key = f'42:train:{seed}:{epoch}:Kvasir:{image_id}:'
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big'))
    box = [float(np.clip(t+rng.uniform(-.1,.1)*size,0,limit))
           for t,size,limit in zip(exact,[r-x,b-y,r-x,b-y],[w,h,w,h])]
    crop = truth[int(np.floor(box[1])):int(np.ceil(box[3])), int(np.floor(box[0])):int(np.ceil(box[2]))]
    return box if crop.any() else exact


def order_at(train, seed, epoch):
    rows = list(train)
    random.Random(f'conv_lora:{seed}:order:{epoch}').shuffle(rows)
    return rows


def spatial(name):
    return '.q_conv.' in name or '.v_conv.' in name


def hash_params(model, which):
    h = hashlib.sha256()
    for n,p in model.named_parameters():
        if which(n,p):
            h.update(n.encode()+b'\0')
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build(base, arm, seed, device='cpu'):
    from segment_anything import sam_model_registry
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sam = sam_model_registry['vit_b']()
    sam.load_state_dict(torch.load(base,map_location='cpu',weights_only=True),strict=True)
    model = PolypSAM(sam,'E0',activation_checkpointing=True)
    model.experiment = 'E3'
    model.sam.mask_decoder.requires_grad_(True)
    # Instantiate the exact stage-4 layers in their original order in BOTH arms.
    # Removing each convolution only after initialization preserves every shared RNG draw.
    for block in model.sam.image_encoder.blocks:
        block.attn.qkv = ConvLoRAQKV(block.attn.qkv,rank=4,alpha=4)
    if arm=='linear':
        for block in model.sam.image_encoder.blocks:
            block.attn.qkv.q_conv = nn.Identity()
            block.attn.qkv.v_conv = nn.Identity()
    count = 0
    for n,p in model.named_parameters():
        allowed = n.startswith('sam.mask_decoder.') or (
            n.startswith('sam.image_encoder.blocks.') and '.attn.qkv.' in n and '.base.' not in n)
        check(p.requires_grad==allowed, 'Unexpected freeze: '+n)
        if allowed:
            count += p.numel()
            if n.endswith(('.q_up.weight','.v_up.weight')):
                check(not torch.count_nonzero(p).item(), 'Nonzero initial update: '+n)
    check(count=={'linear':4205796,'conv':4208148}[arm], 'Trainable parameter count changed')
    audit = dict(trainable_params=count,
                 shared_init_sha256=hash_params(model,lambda n,p:p.requires_grad and not spatial(n)),
                 frozen_sha256=hash_params(model,lambda n,p:not p.requires_grad),
                 spatial_params=sum(p.numel()for n,p in model.named_parameters()if spatial(n)))
    return model.to(device),audit


@torch.inference_mode()
def evaluate(model,root,suites,label,limit):
    from segment_anything import SamPredictor
    from scipy.ndimage import distance_transform_edt
    model.eval()
    pred = SamPredictor(model.sam)
    rows = []
    for ds,recs in suites:
        for rec in recs[:limit]:
            im,truth = metrics.load_pixels(root,rec)
            boxes = dict(rec['boxes'])
            if ds=='Kvasir':
                boxes.update(stress_boxes(boxes['exact'], im.size))
            pred.set_image(np.asarray(im))
            for cond in [*boxes,'point1']:
                if cond=='point1':
                    y,x = np.unravel_index(np.argmax(distance_transform_edt(truth)), truth.shape)
                    kw = dict(point_coords=np.array([[x,y]],dtype=np.float32),point_labels=np.array([1],dtype=np.int32))
                else:
                    kw = dict(box=np.asarray(boxes[cond],dtype=np.float32))
                mask = pred.predict(**kw,multimask_output=False)[0][0].astype(bool)
                dice,iou = metrics.dice_iou(mask,truth)
                row = dict(model=label,dataset=ds,image_id=str(rec['image_id']),instance_id=str(rec['instance_id']),
                           condition=cond,area_group=rec.get('area_group',''),dice=dice,iou=iou)
                if ds=='Kvasir':
                    row['boundary_iou'] = metrics.boundary_iou(mask,truth)
                rows.append(row)
            pred.reset_image()
    if limit is None:
        check(len(rows)==1050, 'Incomplete validation')
    return metrics.summarize_rows(rows),rows


def args_from_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('linear','conv'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--project',type=Path,default=ROOT/'.sam-work/e4_final_round_20261202/project')
    p.add_argument('--vendor',type=Path,default=ROOT/'.work'/('upstream-sam-'+REV[:7]))
    p.add_argument('--base',type=Path,default=ROOT/'exports/sam_vit_b_01ec64.pth')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--val-limit',type=int,help='Pilot only: at most N images per domain')
    cap=p.add_mutually_exclusive_group()
    cap.add_argument('--max-steps',type=int,help='Pilot only: total updates (schedule remains 3500 steps)')
    cap.add_argument('--epochs',type=int,help='Pilot if < 5')
    args=p.parse_args()
    if args.epochs is not None and not 1<=args.epochs<=5:p.error('epochs must be 1..5')
    if args.max_steps is not None and not 1<=args.max_steps<=STEPS:p.error('max-steps must be 1..3500')
    if args.val_limit is not None and args.val_limit<1:p.error('val-limit must be positive')
    if args.save_every<1:p.error('save-every must be positive')
    args.budget = args.max_steps or (args.epochs or 5)*700
    args.pilot = args.budget<STEPS or args.val_limit is not None or args.device=='cpu'
    if args.pilot:
        args.out=args.out/f'pilot_{args.device}_{args.budget}_val{args.val_limit or "all"}'
    return args


def main():
    args = args_from_cli()
    out = args.out
    print(f'arm={args.arm} total_steps={args.budget} pilot={args.pilot} output={out}',flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    check_vendor(args.vendor)
    check(digest(args.base)==BASE,'Base checkpoint mismatch')
    train,suites=inputs(args.project)
    device=torch.device(args.device)
    cuda=device.type=='cuda'
    if cuda:check(torch.cuda.is_bf16_supported(),'CUDA BF16 is required')
    model,audit=build(args.base,args.arm,args.seed,device)
    print(json.dumps(audit),flush=True)
    if args.verify_only:return
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(arm=args.arm,seed=args.seed,budget=args.budget,val_limit=args.val_limit,
             pilot=args.pilot,lr=1e-4,eta_min=1e-5,T_max=STEPS,weight_decay=.01,
             train_precision='bf16' if cuda else 'fp32',val_precision='fp32',tf32=False,
             train_manifest=FROZEN,inputs_sha256=PIXELS,base_sha256=BASE,sam_revision=REV,
             python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
             pillow=PIL.__version__,numpy=np.__version__,device=torch.cuda.get_device_name() if cuda else 'cpu',
             selection='best Kvasir/jitter Dice, earliest epoch breaks ties',**audit)
    trainable=[p for p in model.parameters()if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=STEPS,eta_min=cfg['eta_min'])
    last=out/'last.pt'
    done,history,losses,trace,elapsed=0,[],[],[],0.
    if args.resume:
        state=torch.load(last,map_location='cpu',weights_only=True)
        check(state['config']==cfg,'Resume config does not match; use identical arguments and environment')
        model.load_delta_state_dict(state['delta'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        done,history,losses,trace,elapsed=[state[k] for k in ('done','history','losses','trace','elapsed')]
        check(done==scheduler.last_epoch==700*len(history)+len(trace) or (
            done==scheduler.last_epoch==args.budget and not trace), 'Inconsistent saved step')
        check(len(trace)==len(losses),'Missing prompt trace')
        torch.set_rng_state(state['cpu_rng'])
        if cuda: torch.cuda.set_rng_state(state['cuda_rng'])
        del state
        print(f'Resumed at {done}/{args.budget}',flush=True)
    else:
        check(not any(out.iterdir()),'Output is occupied. Resume with --resume or choose a new path.')
        write(out/'config.json',cfg)

    def snapshot():
        write(last,dict(config=cfg,delta=model.delta_state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),done=done,history=history,losses=losses,
                        trace=trace,elapsed=elapsed,cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if cuda else None))

    label='ConvLoRA' if args.arm=='conv' else 'LinearLoRA'
    if args.pilot:label='Pilot_'+label
    while done<args.budget or losses:
        epoch=len(history)+1
        order=order_at(train,args.seed,epoch)
        end=min(args.budget-(epoch-1)*700,700)
        model.train()
        if cuda:torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        for rec in order[len(losses):end]:
            img,truth=metrics.load_pixels(args.project,rec)
            box=training_box(truth,rec['image_id'],args.seed,epoch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=cuda):
                logits=model(np.asarray(img),box)
                loss=segmentation_loss(logits,truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,max_norm=float('inf'),error_if_nonfinite=True)
            trace.append(dict(step=done+1,image_id=rec['image_id'],box=box,lr=optimizer.param_groups[0]['lr']))
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            del logits,loss
            done+=1
            elapsed+=time.perf_counter()-tick
            if done in (1,5,10) or done%25==0 or len(losses)==end:
                print(f'{label} step={done}/{args.budget} epoch={epoch} loss={statistics.mean(losses):.5f} '
                      f'sec/step={elapsed/len(losses):.3f}',flush=True)
            if done%args.save_every==0 or len(losses)==end:snapshot()
            tick=time.perf_counter()
        peak=torch.cuda.max_memory_allocated()/2**30 if cuda else None
        optimizer.zero_grad(set_to_none=True)
        summary,rows=evaluate(model,args.project,suites,f'{label}_ep{epoch}',args.val_limit)
        score=summary['Kvasir/jitter']['dice_pct']
        improved=score>max((ep['metrics']['Kvasir/jitter']['dice_pct']for ep in history),default=-1.)
        check(hash_params(model,lambda n,p:not p.requires_grad)==audit['frozen_sha256'],'Frozen weights changed')
        rec=dict(epoch=epoch,steps=done,train_seconds=elapsed,peak_gpu_gib=peak,train_loss=statistics.mean(losses),
                 is_best=improved,metrics=summary,pilot=args.pilot,
                 trace_sha256=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest())
        history.append(rec)
        state=dict(experiment='E3_ConvLoRA' if args.arm=='conv' else 'E3',variant='standard',
                   config=cfg,sam_revision=REV,base_sha256=BASE,epoch=epoch,delta=model.delta_state_dict())
        write(out/f'epoch_{epoch}.pt',state)
        write(out/f'train_epoch_{epoch}.json',trace)
        write(out/f'val_epoch_{epoch}_per_sample.csv',rows,metrics.write_csv)
        if improved:
            write(out/'best.pt',state)
            write(out/'best_val_per_sample.csv',rows,metrics.write_csv)
        write(out/'history.json',history)
        print(f'{label} epoch={epoch} Kvasir/jitter={score:.4f}% best={improved}',flush=True)
        elapsed,losses,trace=0.,[],[]
        snapshot()
    best=max(history,key=lambda ep:ep['metrics']['Kvasir/jitter']['dice_pct'])
    write(out/'completed.json',dict(status='complete',steps=done,pilot=args.pilot,selected_epoch=best['epoch'],
                                      selected_sha256=digest(out/'best.pt'),metrics=best['metrics']))
    print(f'DONE {label} selected epoch {best["epoch"]}',flush=True)


if __name__=='__main__':
    main()

