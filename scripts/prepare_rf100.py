"""Audit RF100 labels and prepare source/pixel-disjoint image-level splits."""
import argparse,collections,hashlib,json,os,re,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn
import yaml


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.out.resolve()
    if out.exists():raise FileExistsError(out)
    spec=yaml.safe_load((source/'data.yaml').read_text(encoding='utf-8'));names=spec['names']
    rows=[];parents={};clipped=[]
    def find(i):
        parents.setdefault(i,i)
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(i,j):parents[find(i)]=find(j)
    keys={}
    for split,folder in [('train','train'),('val','valid'),('test','test')]:
        for image in sorted((source/folder/'images').glob('*')):
            if image.suffix.lower() not in {'.jpg','.jpeg','.png'}:continue
            label=source/folder/'labels'/(image.stem+'.txt')
            if not label.is_file():raise ValueError('Missing label '+str(label))
            original=[]
            for line in label.read_text().splitlines():
                if not line.strip():continue
                fields=list(map(float,line.split()))
                if len(fields)!=5 or not np.isfinite(fields).all():raise ValueError('Malformed label')
                c,x,y,w,h=fields
                if c!=int(c) or not 0<=c<len(names) or min(w,h)<=0:raise ValueError('Invalid class/size')
                x1,y1,x2,y2=max(0.,x-w/2),max(0.,y-h/2),min(1.,x+w/2),min(1.,y+h/2)
                if min(x2-x1,y2-y1)<=0:raise ValueError('Box outside image')
                fixed=[int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]
                if not np.allclose(fields,fixed,atol=1e-7):clipped.append({'image':image.name,'original':fields,'clipped':fixed})
                original.append(fixed)
            with Image.open(image) as raw:
                rgb=ImageOps.exif_transpose(raw).convert('RGB')
                if rgb.size!=(640,640):raise ValueError('Expected the pinned stretched 640-square RF100 export')
                pixel=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                small=np.asarray(rgb.convert('L').resize((32,32)),dtype=float);freq=dctn(small,norm='ortho')[:8,:8]
                bits=(freq>np.median(freq.flatten()[1:])).flatten();phash=sum(int(b)<<j for j,b in enumerate(bits))
            row={'image_id':len(rows)+1,'source_file':image.relative_to(source).as_posix(),'original_split':split,
                'source_group':image.stem.split('.rf.')[0], 'file_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
                'pixel_sha256':pixel,'phash':f'{phash:016x}','boxes':original}
            i=len(rows);find(i)
            for key in [('source',row['source_group']),('pixel',pixel)]:
                if key in keys:union(i,keys[key])
                else:keys[key]=i
            rows.append(row)
    if len(rows)!=594 or len(names)!=14:raise ValueError('Unexpected pinned dataset counts')
    groups=collections.defaultdict(list)
    for i,row in enumerate(rows):groups[find(i)].append(row)
    priority={'test':0,'val':1,'train':2};kept=[];excluded=[]
    for group in groups.values():
        group.sort(key=lambda r:(priority[r['original_split']],r['source_file']))
        kept.append(group[0])
        for row in group[1:]:excluded.append({'source_file':row['source_file'],'original_split':row['original_split'],
            'reason':'same source identifier or exact pixels as '+group[0]['source_file']})
    candidates=[]
    for i,row in enumerate(kept):
        for other in kept[:i]:
            if row['original_split']!=other['original_split']:
                distance=(int(row['phash'],16)^int(other['phash'],16)).bit_count()
                if distance<=4:candidates.append({'a':row['source_file'],'b':other['source_file'],'hamming':distance})
    out.mkdir(parents=True);counts=collections.Counter();objects=collections.defaultdict(collections.Counter)
    for row in kept:
        split=row['original_split'];image=source/row['source_file'];target=out/split/'images'/image.name
        target.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(image,target)
        except OSError:shutil.copy2(image,target)
        labels=out/split/'labels'/(image.stem+'.txt');labels.parent.mkdir(parents=True,exist_ok=True)
        labels.write_text(''.join(f'{int(v[0])} '+' '.join(f'{x:.10f}' for x in v[1:])+'\n' for v in row['boxes']),encoding='utf-8',newline='\n')
        row.update(split=split,file=target.relative_to(out).as_posix(),label_file=labels.relative_to(out).as_posix(),
                   label_sha256=hashlib.sha256(labels.read_bytes()).hexdigest())
        counts[split]+=1;objects[split].update(names[v[0]] for v in row['boxes'])
    dataset={'path':'.','train':'train/images','val':'val/images','test':'test/images','names':names,'nc':len(names)}
    (out/'data.yaml').write_text(yaml.safe_dump(dataset,sort_keys=False),encoding='utf-8',newline='\n')
    manifest=out/'manifest.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in sorted(kept,key=lambda r:r['image_id'])),encoding='utf-8',newline='\n')
    audit={'dataset':'RF100 coral-lwptl','classes':names,'original_images':len(rows),'counts':dict(counts),
        'objects_per_class':{k:dict(v) for k,v in objects.items()},'excluded':excluded,'clipped_boxes':clipped,
        'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'exact_pixel_and_source_id_cross_split_duplicates_after_preparation':0,
        'near_duplicate_cross_split_candidates_phash_le4':candidates,
        'split_scope':'original image-level split; source-ID/exact-pixel duplicates prefer test, then val; not site/video/individual-disjoint',
        'near_duplicate_scope':'pHash audit is a candidate screen, not a proof of absence of near duplicates',
        'task':'14 growth forms, not four-class health assessment'}
    (out/'split-audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
