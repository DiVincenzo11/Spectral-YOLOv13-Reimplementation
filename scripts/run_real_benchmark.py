"""Freeze the protocol, train every requested model, then touch test images."""
import argparse,copy,json,os,sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spectral_yolo
import torch
from spectral_yolo.model import read_config
from spectral_yolo.benchmark import train_one,evaluate_checkpoint,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--backbone',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seeds',default='42,43,44');p.add_argument('--variants',default='native,control,spectral')
    p.add_argument('--device',default='cuda:0');p.add_argument('--skip-test',action='store_true')
    a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    audit=json.loads((a.data_root/'split-audit.json').read_text());names=audit['classes']
    manifest=[json.loads(l) for l in (a.data_root/'manifest.jsonl').read_text().splitlines() if l.strip()]
    config=read_config(spectral_yolo.ROOT/'configs/paper.yaml');config['classes']=names
    config['model'].update(scale='n',neck_width=64,embedding_dim=64,bio_mamba=False)
    config['train'].update(image_size=320,epochs=a.epochs,batch_size=a.batch,workers=a.workers,pin_memory=True,
                           warmup_epochs=min(3,a.epochs),spectral_augmentation=False,mosaic=0.,close_mosaic=0,amp=True)
    variants=a.variants.split(',');seeds=list(map(int,a.seeds.split(',')))
    if not set(variants)<={'native','control','spectral'}:raise ValueError('Unknown variant')
    a.out.mkdir(parents=True,exist_ok=False)
    protocol={'dataset':'RF100 coral-lwptl','task':'14 growth forms; not coral health labels; no temporal validation',
        'counts':audit['counts'],'classes':names,'seeds':seeds,'variants':variants,'config':config,
        'initialization_sha256':sha256(a.backbone),'manifest_sha256':sha256(a.data_root/'manifest.jsonl'),
        'selection':'validation COCO bbox AP50:95; test used only after every training run',
        'comparison':'equal epochs/images/batch/optimizer/augmentations, shared pretrained backbone tensors; parameter counts and compute differ',
        'common_evaluation':{'precision':'float32','confidence_floor':.001,'nms_iou':.7,'max_detections':100},
        'unseen_training_class':'Columnar has no train examples in this RF100 split; retain all 14 labels; report GT-present category counts'}
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    runs=[]
    for seed in seeds:
        for variant in variants:
            cfg=copy.deepcopy(config);cfg['seed']=seed;cfg['experiment']=variant
            cfg['model'].update(detector='native' if variant=='native' else 'spectral',wio=variant=='spectral',cp_head=variant=='spectral')
            folder=a.out/f'{variant}-seed{seed}'
            train_one(cfg,a.data_root/'data.yaml',manifest,a.backbone,folder,a.device)
            runs.append((variant,seed,folder))
    if a.skip_test:return
    results=[]
    for variant,seed,folder in runs:
        report=evaluate_checkpoint(folder/'best.pt',a.data_root/'data.yaml',manifest,folder/'evaluation',a.device,a.batch)
        result={'variant':variant,'seed':seed,**{k:report[k] for k in ['map50','map50_95','recall_max100','selected_epoch','checkpoint_sha256']}}
        results.append(result);print(json.dumps({'stage':'test',**result}),flush=True)
    (a.out/'summary.json').write_text(json.dumps({'protocol':protocol,'results':results},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
