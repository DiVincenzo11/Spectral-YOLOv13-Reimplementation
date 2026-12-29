"""Re-evaluate an already selected RF100 checkpoint with the published COCO protocol."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spectral_yolo
import torch
from spectral_yolo.benchmark import evaluate_checkpoint,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--batch',type=int,default=16)
    a=p.parse_args();torch.set_num_threads(4)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    manifest=a.data_root/'manifest.jsonl'
    if saved.get('format_version')!=2 or saved.get('manifest_sha256')!=sha256(manifest):
        raise ValueError('Expected the selected real-benchmark checkpoint and its prepared manifest')
    rows=[json.loads(l) for l in manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    report=evaluate_checkpoint(a.checkpoint,a.data_root/'data.yaml',rows,a.out,a.device,a.batch)
    print(json.dumps({k:v for k,v in report.items() if k not in {'per_class','legacy_ap'}},indent=2))


if __name__=='__main__':main()
