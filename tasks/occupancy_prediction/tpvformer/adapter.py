import importlib

from ..common.runtime import adapt_geometry, current_metadata, normalized_image


class Adapter:
    history = (0,)

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmseg.models import build_segmentor
        importlib.import_module("tpvformer04")
        self.lovasz = importlib.import_module("utils.lovasz_losses").lovasz_softmax
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.use_grid_mask = False
        self.config.img_backbone.with_cp = True
        self.config.tpv_aggregator.nbr_classes = 17
        self.config.tpv_aggregator.update(scale_h=2, scale_w=2, scale_z=2)
        self.config.tpv_head.encoder.transformerlayers.attn_cfgs[1].num_cams = 4
        self.model = build_segmentor(self.config)
        self.model.init_weights()
        self.model.to(device)

    def logits(self, sensor):
        return self.model(img=normalized_image(sensor, self.device), img_metas=current_metadata(sensor))

    def loss(self, sensor, target):
        import torch
        from torch.nn import functional as F
        logits = self.logits(sensor)
        labels = torch.from_numpy(target.astype("int64")).unsqueeze(0).to(self.device)
        return dict(loss_ce=F.cross_entropy(logits, labels, ignore_index=255),
                    loss_lovasz=self.lovasz(logits.softmax(dim=1), labels, ignore=255))

    def predict(self, sensor):
        return self.logits(sensor).argmax(1)[0].cpu().numpy()
