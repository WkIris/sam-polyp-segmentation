"""Verify a matched pair and print validation differences in percentage points."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require(expr, msg):
    if not expr:
        raise ValueError(msg)


def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    data={tuple(r[k]for k in ('dataset','image_id','instance_id','condition','area_group')):r for r in rows}
    require(len(data)==len(rows),'Duplicated rows')
    return data


def verify(root,arm,allow_pilot):
    cfg=read(root/'config.json')
    summary=read(root/'completed.json')
    hist=read(root/'history.json')
    require(cfg['arm']==arm and summary['status']=='complete','Wrong arm or incomplete run')
    require(cfg['pilot']==summary['pilot'] and summary['steps']==cfg['budget'],'Budget mismatch')
    require(allow_pilot or not cfg['pilot'],'Pilot data are not accepted without --allow-pilot')
    require(cfg['T_max']==3500 and (cfg['pilot'] or cfg['budget']==3500),'Schedule mismatch')
    require(len(hist)==(cfg['budget']+699)//700,'Wrong epoch count')
    best=max(hist,key=lambda r:r['metrics']['Kvasir/jitter']['dice_pct'])
    require(best['epoch']==summary['selected_epoch'],'Selected wrong checkpoint')
    require(hashlib.sha256((root/'best.pt').read_bytes()).hexdigest()==summary['selected_sha256'],'Checkpoint hash')
    require((root/'best_val_per_sample.csv').read_bytes()==
            (root/f"val_epoch_{best['epoch']}_per_sample.csv").read_bytes(),'Wrong selected CSV')
    for ep,row in enumerate(hist,1):
        trace=read(root/f'train_epoch_{ep}.json')
        require(len(trace)==min(700,cfg['budget']-(ep-1)*700),'Wrong training steps')
        require(hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest()==row['trace_sha256'],
                'Corrupt order, learning rate or prompt trace')
    return cfg,hist


def compare(linear,conv,allow_pilot):
    a,left=verify(linear,'linear',allow_pilot)
    b,right=verify(conv,'conv',allow_pilot)
    for field in ('arm','trainable_params','spatial_params'):
        a.pop(field)
        b.pop(field)
    require(a==b,'Mismatch in protocol, device, seed, data, initial model or software versions')
    require([r['trace_sha256']for r in left]==[r['trace_sha256']for r in right],
            'Order, learning rates or prompts differed between arms')
    print('PILOT ONLY' if a['pilot'] else 'Matched 3500-step ablation')
    print('Training sequence verified.',a['budget'],'updates')
    for label,filename in [('final',f'val_epoch_{len(left)}_per_sample.csv'),('selected','best_val_per_sample.csv')]:
        l,r=records(linear/filename),records(conv/filename)
        require(l.keys()==r.keys() and (a['pilot'] or len(l)==1050),'Unmatched validation scores')
        for ds,condition,metric in [('Kvasir','jitter','boundary_iou'),('Kvasir','jitter','dice'),
                                    ('Kvasir','loose30','dice'),('COCO','jitter','iou'),('COCO','point1','iou')]:
            ids=[k for k in l if k[0]==ds and k[3]==condition]
            av,bv=[100*mean(float(t[k][metric])for k in ids)for t in [l,r]]
            print(f'{label} {ds}/{condition} {metric} n={len(ids)} linear={av:.5f} conv={bv:.5f} diff={bv-av:+.5f}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('linear',type=Path)
    p.add_argument('conv',type=Path)
    p.add_argument('--allow-pilot',action='store_true')
    a=p.parse_args()
    compare(a.linear,a.conv,a.allow_pilot)

