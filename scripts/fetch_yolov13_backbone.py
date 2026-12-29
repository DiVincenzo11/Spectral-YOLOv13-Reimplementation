"""Convert a hash-pinned official checkpoint to tensor-only backbone weights.

The official release serializes a Python model object. This explicit conversion
loads only that exact trusted upstream asset; normal training uses safe loading.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spectral_yolo
import torch

URL='https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt'
SHA256='6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--source',type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    source=a.source or a.out.with_name('official-yolov13n.pt')
    if not source.exists():
        source.parent.mkdir(parents=True,exist_ok=True)
        with requests.get(URL,stream=True,timeout=90) as response:
            response.raise_for_status()
            with source.open('xb') as f:
                for block in response.iter_content(1024*1024):f.write(block)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=SHA256:raise ValueError('Official checkpoint differs from the reviewed asset')
    original=torch.load(source,map_location='cpu',weights_only=False)
    model=original.get('ema') or original['model']
    state={}
    for key,value in model.float().state_dict().items():
        parts=key.split('.')
        if parts[0]=='model' and int(parts[1])<9:state['.'.join(parts[1:])]=value.detach().cpu().clone()
    from spectral_yolo.model import SpectralYOLO,read_config
    config=read_config(spectral_yolo.ROOT/'configs/smoke.yaml');config['model']['bio_mamba']=False
    check=SpectralYOLO(config);check.backbone.load_state_dict(state,strict=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':state,'source_url':URL,'source_sha256':digest,'scope':'COCO pretrained YOLOv13n layers 0-8 only'},a.out)
    torch.load(a.out,map_location='cpu',weights_only=True)
    print(json.dumps({'file':a.out.name,'sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'source_sha256':digest,'keys':len(state)}))


if __name__=='__main__':main()
