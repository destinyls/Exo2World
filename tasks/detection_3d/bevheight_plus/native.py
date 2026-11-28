"""Native vehicle-side transformer with bounded height ray intersections."""

import torch
from mmdet.models import NECKS
from mmdet3d.models.necks.view_transformer import LSSViewTransformerBEVDepth

from .geometry import lift_height


@NECKS.register_module()
class GenieDriveHeightViewTransformer(LSSViewTransformerBEVDepth):
    def get_lidar_coor_height(self, rots, trans, cam2imgs, post_rots, post_trans,
                             sensor2virtuals, reference_heights, bda):
        batch, cameras = rots.shape[:2]
        points = self.frustum_height.to(rots)[None, None] - post_trans[:, :, None, None, None]
        points = (torch.linalg.inv(post_rots)[:, :, None, None, None] @ points.unsqueeze(-1)).squeeze(-1)
        matrix = torch.eye(4, dtype=rots.dtype, device=rots.device).expand(batch, cameras, 4, 4).clone()
        matrix[..., :3, :3], matrix[..., :3, 3] = rots, trans
        result, valid = lift_height(points, matrix[:, :, None, None, None], cam2imgs[:, :, None, None, None])
        result = (bda[:, None, None, None, None] @ result.unsqueeze(-1)).squeeze(-1)
        return torch.where(valid[..., None], result, torch.full_like(result, -10000.))
