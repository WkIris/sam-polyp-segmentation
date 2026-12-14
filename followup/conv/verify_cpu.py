"""Independently verify the 3500 prompts and initialization against the archived trainer."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch
import numpy as np
from PIL import Image

import train
import run_stage4_conv_lora as stage4


def main():
    root=train.ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=root/'.sam-work/e4_final_round_20261202/project')
    p.add_argument('--vendor',type=Path,default=root/'.work/upstream-sam-6fdee8f')
    p.add_argument('--base',type=Path,default=root/'exports/sam_vit_b_01ec64.pth')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    torch.set_num_threads(2)
    train.check_vendor(args.vendor)
    train.check(train.digest(args.base)==train.BASE,'Base weights changed')
    rows,suites=train.inputs(args.project)
    # Import the original make_boxes function, never call prepare/load_inputs.
    sys.path.insert(0,str(args.project/'baseline'))
    from evaluate_sam import make_boxes
    boxes={}
    for row in rows:
        with Image.open(args.project/row['mask_path']) as im:
            truth=np.asarray(im.convert('L'))>=128
        idx=row['image_id']
        for ep in range(1,6):
            a=train.training_box(truth,idx,args.seed,ep)
            b=make_boxes(truth,f'train:{args.seed}:{ep}:Kvasir:{idx}:')['jitter']
            train.check(a==b,f'Prompt mismatch {ep} {idx}')
            boxes[ep,idx]=a
    for row in suites[0][1]:
        with Image.open(args.project/row['mask_path']) as im:
            truth=np.asarray(im.convert('L'))>=128
        train.check(row['boxes']==make_boxes(truth,row['image_id']),'Validation box changed')
    traces=[]
    for ep in range(1,6):
        expected=list((args.project/'splits/train.txt').read_text(encoding='utf-8-sig').splitlines())
        random.Random(f'conv_lora:{args.seed}:order:{ep}').shuffle(expected)
        ids=[r['image_id']for r in train.order_at(rows,args.seed,ep)]
        train.check(ids==[Path(n).stem for n in expected],f'Order mismatch {ep}')
        traces.append([(i,boxes[ep,i]) for i in ids])
    print('3500 training prompts and orders + 150 validation prompt pairs verified',
          hashlib.sha256(json.dumps(traces).encode()).hexdigest(),flush=True)

    # Point the archived builder at the verified sources without consulting its cloud directories.
    stage4.setup_paths=lambda:None
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    original=stage4.build_conv_lora_model(args.base,torch.device('cpu'))
    want=train.hash_params(original,lambda n,p:True)
    shared=train.hash_params(original,lambda n,p:not train.spatial(n))
    rng=torch.get_rng_state()
    del original
    gc.collect()
    checks={}
    for arm,expected in [('linear',shared),('conv',want)]:
        model,audit=train.build(args.base,arm,args.seed)
        train.check(torch.equal(torch.get_rng_state(),rng),'Changed initial RNG')
        train.check(train.hash_params(model,lambda n,p:True)==expected,'Different initialization')
        checks[arm]=audit
        del model
        gc.collect()
    for field in ['shared_init_sha256','frozen_sha256']:
        train.check(checks['linear'][field]==checks['conv'][field],f'Differing {field}')
    train.check(checks['conv']['trainable_params']-checks['linear']['trainable_params']==2352,'Count changed')
    print(json.dumps(checks,indent=2))
    print('PASS. Same initial tensors and RNG as the stage-4 builder in this environment.')


if __name__=='__main__':
    main()

