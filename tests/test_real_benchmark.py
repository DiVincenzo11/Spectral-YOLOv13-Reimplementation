from pathlib import Path
import pytest
import torch
from spectral_yolo.model import read_config,load_checkpoint
from spectral_yolo.baseline import NativeYOLO,NativeLoss
from spectral_yolo.wavelet import WaveletGate
from spectral_yolo.benchmark import coco_report

ROOT=Path(__file__).resolve().parents[1]


def test_wavelet_backward_with_autocast_and_lower_precision_input():
    module=WaveletGate(2)
    x=torch.randn(2,2,8,8,dtype=torch.bfloat16,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        y=module(x);loss=y.float().square().mean()
    loss.backward()
    assert y.dtype==x.dtype and torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())


def test_native_loss_decode_and_safe_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(2)
    config=read_config(ROOT/'configs/smoke.yaml');config['model'].update(detector='native',bio_mamba=False)
    model=NativeYOLO(config).train()
    images=torch.rand(2,3,64,64)
    batch={'img':images,'cls':torch.tensor([[0.],[1.]]),'batch_idx':torch.tensor([0,1]),
           'bboxes':torch.tensor([[.5,.5,.3,.3],[.4,.4,.2,.2]])}
    loss,_=NativeLoss(model)(model(images),batch);loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    with torch.no_grad():expected=model.decode(model(images))
    path=tmp_path/'model.pt';torch.save({'config':config,'model':model.state_dict(),'task':'detect'},path)
    loaded,_=load_checkpoint(path);loaded.eval()
    with torch.no_grad():actual=loaded.decode(loaded(images))
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b)


def test_coco_ap_known_false_positive_and_absent_category():
    images=[{'id':1,'width':64,'height':64}]
    annotations=[{'id':1,'image_id':1,'category_id':0,'bbox':[0,0,10,10],'area':100,'iscrowd':0}]
    perfect=[{'image_id':1,'category_id':0,'bbox':[0,0,10,10],'score':.9}]
    report=coco_report(['a','absent'],images,annotations,perfect)
    assert report['map50_95']==pytest.approx(1.) and report['evaluated_classes_with_gt']==1
    assert report['per_class'][1]['ap50'] is None
    false={'image_id':1,'category_id':0,'bbox':[30,30,10,10],'score':.99}
    assert coco_report(['a','absent'],images,annotations,[false,*perfect])['map50']==pytest.approx(.5)
    assert coco_report(['a'],images,annotations,[])['map50_95']==0


def test_prediction_restores_letterbox_coordinates_and_supports_fourteen_labels(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from PIL import Image
    import spectral_yolo.predict as module
    class Controlled:
        config={'classes':[str(i) for i in range(14)],'train':{'image_size':64}}
        def eval(self):return self
        def __call__(self,images):
            assert images.shape==(1,3,64,64)
            return images
        def decode(self,raw):
            scores=torch.zeros(1,1,14);scores[0,0,13]=.8
            return torch.tensor([[[12.8,22.4,51.2,41.6]]]),scores
    monkeypatch.setattr(module,'load_checkpoint',lambda *args:(Controlled(),{'task':'detect'}))
    image=tmp_path/'input.png';Image.new('RGB',(100,50),'gray').save(image)
    out=tmp_path/'output.png'
    module.predict(SimpleNamespace(threads=2,checkpoint='test-double',device='cpu',image=image,out=out,conf=.1))
    report=json.loads(out.with_suffix('.json').read_text())
    assert report['detections'][0]['class']=='13'
    assert report['detections'][0]['xyxy']==pytest.approx([20.,10.,80.,40.],abs=1e-4)
