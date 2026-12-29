"""Matched-budget real-image comparison with validation-only selection."""
from contextlib import redirect_stdout
from copy import deepcopy
import gc,hashlib,io,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from ultralytics.utils.ops import xywh2xyxy
from .model import SpectralYOLO,read_config,load_checkpoint
from .baseline import NativeYOLO,NativeLoss
from .loss import DetectionLoss
from .data import detection_loader,move_detection
from .metrics import DetectionMetrics,postprocess


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def build(config):
    return NativeYOLO(config) if config['model'].get('detector')=='native' else SpectralYOLO(config)


def initialize_backbone(model,path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    state=checkpoint['state_dict']
    if isinstance(model,NativeYOLO):
        target={key:value for key,value in model.body.model.state_dict().items() if int(key.split('.')[0])<9}
        if target.keys()!=state.keys():raise ValueError('Native backbone keys differ')
        for key,value in target.items():value.copy_(state[key])
        loaded={key:value for key,value in model.body.model.state_dict().items() if int(key.split('.')[0])<9}
    else:
        model.backbone.load_state_dict(state,strict=True);loaded=model.backbone.state_dict()
    if not all(torch.equal(value.cpu(),state[key]) for key,value in loaded.items()):raise ValueError('Backbone tensor copy mismatch')
    h=hashlib.sha256()
    for key,value in sorted(loaded.items()):h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return {'backbone_file_sha256':sha256(path),'initial_backbone_tensor_sha256':h.hexdigest(),
            'scope':'identical official COCO-pretrained layers 0-8; all necks and task heads newly initialized',
            'source_sha256':checkpoint['source_sha256']}


def coco_report(names,images,annotations,predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    output=io.StringIO()
    with redirect_stdout(output):
        gt=COCO();gt.dataset={'info':{},'images':images,'annotations':annotations,
                              'categories':[{'id':i,'name':name} for i,name in enumerate(names)]};gt.createIndex()
        if predictions:det=gt.loadRes(predictions)
        else:
            det=COCO();det.dataset={**gt.dataset,'annotations':[]};det.createIndex()
        evaluation=COCOeval(gt,det,'bbox');evaluation.params.imgIds=[v['id'] for v in images]
        evaluation.evaluate();evaluation.accumulate();evaluation.summarize()
    counts={c:sum(a['category_id']==c for a in annotations) for c in range(len(names))}
    per_class=[]
    for c,name in enumerate(names):
        precision=evaluation.eval['precision'][:,:,c,0,-1];valid=precision[precision>=0]
        p50=evaluation.eval['precision'][0,:,c,0,-1];p50=p50[p50>=0]
        per_class.append({'class':name,'ground_truth':counts[c],
                          'ap50':float(p50.mean()) if len(p50) else None,
                          'ap50_95':float(valid.mean()) if len(valid) else None})
    return {'images':len(images),'ground_truth_boxes':len(annotations),'map50_95':float(evaluation.stats[0]),
            'map50':float(evaluation.stats[1]),'map75':float(evaluation.stats[2]),'recall_max100':float(evaluation.stats[8]),
            'per_class':per_class,'ap_protocol':'pycocotools COCO bbox AP; IoU .50:.05:.95; maxDets=100; absent-GT classes excluded',
            'evaluated_classes_with_gt':sum(v>0 for v in counts.values())}


@torch.inference_mode()
def evaluate_model(model,loader,manifest,device):
    model.eval();by_file={Path(row['file']).name:row for row in manifest}
    images=[];annotations=[];predictions=[];per_image=[];times=[]
    legacy=DetectionMetrics(model.config['classes'])
    for batch in loader:
        batch=move_detection(batch,device)
        if torch.device(device).type=='cuda':torch.cuda.synchronize()
        started=time.perf_counter()
        boxes,scores=model.decode(model(batch['img']))
        detections=postprocess(boxes,scores,conf=.001,nms_iou=.7,max_det=100)
        if torch.device(device).type=='cuda':torch.cuda.synchronize()
        times.append((time.perf_counter()-started,len(batch['img'])))
        height,width=batch['img'].shape[-2:]
        for i,detection in enumerate(detections):
            detection[:,[0,2]]=detection[:,[0,2]].clamp(0,width)
            detection[:,[1,3]]=detection[:,[1,3]].clamp(0,height)
            detection=detection[(detection[:,2]>detection[:,0])&(detection[:,3]>detection[:,1])]
            mask=batch['batch_idx'].long()==i
            truth=xywh2xyxy(batch['bboxes'][mask]*boxes.new_tensor([width,height,width,height]));labels=batch['cls'][mask].flatten()
            legacy.update(detection,truth,labels)
            row=by_file[Path(batch['im_file'][i]).name];identifier=row['image_id']
            images.append({'id':identifier,'width':640,'height':640,'file_name':row['file']})
            # All pinned RF100 inputs are 640-square; restore that coordinate frame.
            factor=640/width
            for box,label in zip((truth*factor).cpu().tolist(),labels.cpu().tolist()):
                x1,y1,x2,y2=box
                annotations.append({'id':len(annotations)+1,'image_id':identifier,'category_id':int(label),
                                    'bbox':[x1,y1,x2-x1,y2-y1],'area':(x2-x1)*(y2-y1),'iscrowd':0})
            current=[]
            for x1,y1,x2,y2,score,label in detection.cpu().tolist():
                prediction={'image_id':identifier,'category_id':int(label),'score':score,
                            'bbox':[factor*x1,factor*y1,factor*(x2-x1),factor*(y2-y1)]}
                predictions.append(prediction);current.append(prediction)
            per_image.append({'image_id':identifier,'file':row['file'],'predictions':current})
    report=coco_report(model.config['classes'],images,annotations,predictions)
    report.update(confidence_floor=.001,nms_iou=.7,max_detections=100,inference_precision='float32',
                  detector_input=model.config['train']['image_size'],
                  inference_and_nms_seconds=sum(t for t,n in times),timed_images=sum(n for t,n in times),
                  legacy_ap=legacy.compute())
    return report,per_image,{'images':images,'annotations':annotations,'predictions':predictions}


def train_one(config,data,manifest,backbone,out,device):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);seed_all(config['seed'])
    model=build(config);initialization=initialize_backbone(model,backbone);model.to(device)
    criterion=NativeLoss(model) if isinstance(model,NativeYOLO) else DetectionLoss(model)
    settings=config['train'];train_loader=detection_loader(data,config,'train');val_loader=detection_loader(data,config,'val')
    decay=[];no_decay=[]
    for name,parameter in model.named_parameters():
        if parameter.requires_grad:(no_decay if parameter.ndim<2 or getattr(parameter,'_no_weight_decay',False) else decay).append(parameter)
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':settings['weight_decay']},{'params':no_decay,'weight_decay':0}],lr=settings['learning_rate'])
    amp=settings['amp'] and torch.device(device).type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=1024.)
    best=-1.;history=[];total_steps=settings['epochs']*len(train_loader);warmup=settings['warmup_epochs']*len(train_loader);step=0
    metadata={'config':config,'initialization':initialization,'parameters':sum(p.numel() for p in model.parameters()),
              'train_images':len(train_loader.dataset),'validation_images':len(val_loader.dataset),
              'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':device,
              'gpu':torch.cuda.get_device_name(device) if torch.device(device).type=='cuda' else None,
              'selection':'validation COCO bbox mAP50:95; test excluded','optimizer':'AdamW; no model EMA',
              'amp_initial_scale':1024.,'overflow_policy':'GradScaler skips overflowing steps and adjusts scale; counts recorded',
              'manifest_sha256':sha256(Path(data).parent/'manifest.jsonl')}
    (out/'config.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8');started=time.perf_counter()
    for epoch in range(settings['epochs']):
        model.train();loss_sum=0.;seen=0;epoch_start=time.perf_counter();components={};overflow_steps=0
        for batch in train_loader:
            factor=(step+1)/max(1,warmup) if step<warmup else .01+.99*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))/2
            for group in optimizer.param_groups:group['lr']=settings['learning_rate']*factor
            batch=move_detection(batch,device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type,dtype=torch.float16,enabled=amp):
                loss,stats=criterion(model(batch['img']),batch)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),settings['grad_clip'])
            if not torch.isfinite(norm):
                if not amp:raise FloatingPointError('Nonfinite FP32 gradients')
                overflow_steps+=1
            scaler.step(optimizer);scaler.update();n=len(batch['img']);loss_sum+=float(loss.detach())*n;seen+=n
            for key,value in stats.items():components[key]=components.get(key,0.)+float(value)*n
            step+=1
        validation,_,_=evaluate_model(model,val_loader,manifest,device)
        entry={'epoch':epoch+1,'train_loss':loss_sum/seen,'amp_overflow_skipped_steps':overflow_steps,
               'amp_scale':scaler.get_scale(),'train_components':{k:v/seen for k,v in components.items()},
               'learning_rate':optimizer.param_groups[0]['lr'],'validation':{k:v for k,v in validation.items() if k not in {'per_class','legacy_ap'}},
               'epoch_seconds':time.perf_counter()-epoch_start}
        history.append(entry)
        if validation['map50_95']>best:
            best=validation['map50_95']
            checkpoint={'format_version':2,'config':deepcopy(config),'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'epoch':epoch+1,'task':'detect','initialization':initialization,'manifest_sha256':metadata['manifest_sha256'],
                        'selected_by':'validation_coco_map50_95','validation':validation,
                        'status':'New RF100 coral growth-form training; NOT original Spectral-YOLOv13 paper weights'}
            torch.save(checkpoint,out/'best.pt')
            (out/'best-validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'model':config['experiment'],'seed':config['seed'],'epoch':epoch+1,'loss':entry['train_loss'],
                          'val_map50':validation['map50'],'val_map50_95':validation['map50_95'],
                          'amp_overflows':overflow_steps,'seconds':entry['epoch_seconds']}),flush=True)
    completion={'epochs_completed':len(history),'seconds':time.perf_counter()-started,'best_validation_map50_95':best,
                'best_checkpoint_sha256':sha256(out/'best.pt')}
    (out/'completion.json').write_text(json.dumps(completion,indent=2)+'\n',encoding='utf-8')
    del model,criterion,optimizer,train_loader,val_loader;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return completion


def evaluate_checkpoint(checkpoint,data,manifest,out,device='cuda:0',batch=16):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    model,saved=load_checkpoint(checkpoint,device)
    loader=detection_loader(data,model.config,'test',batch)
    report,per_image,records=evaluate_model(model,loader,manifest,device)
    report.update(checkpoint_sha256=sha256(checkpoint),manifest_sha256=sha256(Path(data).parent/'manifest.jsonl'),
                  selected_epoch=saved['epoch'],split='test',classes=model.config['classes'],original_paper_performance_reproduced=False)
    out.mkdir(parents=True)
    for name,value in [('test.json',report),('per-image.json',per_image),('coco-records.json',records)]:
        (out/name).write_text(json.dumps(value,separators=(',',':'))+'\n',encoding='utf-8')
    del model,loader;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return report
