"""Download a pinned CC-BY-4.0 RF100 coral mirror without API credentials."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import requests

REPO='LibreYOLO/coral-lwptl'
REVISION='83f0a33679b0c845a8370cc2541d745157820fe1'
HOMEPAGE='https://universe.roboflow.com/roboflow-100/coral-lwptl'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    url=f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true&limit=1000'
    items=[]
    while url:
        response=requests.get(url,timeout=60);response.raise_for_status();items.extend(response.json())
        url=response.links.get('next',{}).get('url')
    files=[item for item in items if item['type']=='file']
    def fetch(item):
        path=(out/item['path']).resolve()
        if not path.is_relative_to(out):raise ValueError('Unexpected dataset path')
        path.parent.mkdir(parents=True,exist_ok=True)
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item["path"]}'
        for attempt in range(3):
            response=requests.get(url,timeout=90)
            if response.status_code in [429,500,502,503,504] and attempt<2:
                time.sleep(1+attempt);continue
            response.raise_for_status();break
        data=response.content
        if len(data)!=item['size']:raise ValueError('Size mismatch: '+item['path'])
        if item.get('lfs'):
            expected=item['lfs']['oid'];actual=hashlib.sha256(data).hexdigest()
        else:
            expected=item['oid'];actual=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if actual!=expected:raise ValueError('Pinned content hash mismatch: '+item['path'])
        path.write_bytes(data)
        return {'file':item['path'],'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    records=[];started=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for record in pool.map(fetch,files):
            records.append(record)
            if len(records)%100==0:print(json.dumps({'downloaded':len(records),'total':len(files),'seconds':time.perf_counter()-started}),flush=True)
    provenance={'dataset':'RF100 coral-lwptl','homepage':HOMEPAGE,'mirror':'https://huggingface.co/datasets/'+REPO,
                'revision':REVISION,'license':'CC BY 4.0','task':'14-class coral growth-form object detection; NOT four-class coral health or temporal forecasting',
                'files':records,'seconds':time.perf_counter()-started}
    (out/'download-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(records),'bytes':sum(r['bytes'] for r in records),'seconds':time.perf_counter()-started}),flush=True)


if __name__=='__main__':main()
