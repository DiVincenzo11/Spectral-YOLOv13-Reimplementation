"""Native upstream YOLOv13 control; no WIO neck or prototype classifier."""
from copy import deepcopy
from types import SimpleNamespace
import torch
from torch import nn
from . import VENDOR


class NativeYOLO(nn.Module):
    def __init__(self,config):
        super().__init__()
        from .model import read_config
        from ultralytics.nn.tasks import DetectionModel
        cfg=read_config(VENDOR/'ultralytics/cfg/models/v13/yolov13.yaml')
        cfg.update(scale=config['model']['scale'],nc=len(config['classes']))
        self.body=DetectionModel(cfg=cfg,ch=3,nc=len(config['classes']),verbose=False)
        self.body.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
        self.config=deepcopy(config)
        self.forecast=None

    def forward(self,images):return self.body(images)

    def decode(self,raw):
        # Native eval output is (decoded xywh+sigmoid scores, feature maps).
        from ultralytics.utils.ops import xywh2xyxy
        decoded=raw[0] if isinstance(raw,tuple) else raw
        decoded=decoded.transpose(1,2)
        return xywh2xyxy(decoded[...,:4]),decoded[...,4:]


class NativeLoss:
    def __init__(self,model):
        from ultralytics.utils.loss import v8DetectionLoss
        self.loss=v8DetectionLoss(model.body)

    def __call__(self,raw,batch):
        loss,terms=self.loss(raw,batch)
        # Upstream multiplies its batch-averaged objective by batch size.
        # Normalize once so the common trainer clips batch-averaged gradients.
        return loss/len(batch['img']),{'box':float(terms[0]),'cls':float(terms[1]),'dfl':float(terms[2])}
