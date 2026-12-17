from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Camera:
    """OpenCV world-to-camera transform: +x right, +y down, +z forward."""
    world_to_camera: torch.Tensor
    intrinsics: torch.Tensor
    width: int
    height: int
    name: str = "view"

    def to(self, device):
        return Camera(self.world_to_camera.to(device), self.intrinsics.to(device),
                      self.width, self.height, self.name)

    @property
    def center(self):
        return torch.linalg.inv(self.world_to_camera)[:3, 3]

    def rays(self):
        """World-space camera-to-scene unit rays at pixel centers, [1,3,H,W]."""
        y, x = torch.meshgrid(torch.arange(self.height, device=self.intrinsics.device),
                              torch.arange(self.width, device=self.intrinsics.device), indexing="ij")
        pixel = torch.stack((x+0.5, y+0.5, torch.ones_like(x)), -1).to(self.intrinsics.dtype)
        camera_rays = pixel @ torch.linalg.inv(self.intrinsics).T
        world_rays = camera_rays @ self.world_to_camera[:3, :3]
        return F.normalize(world_rays, dim=-1).permute(2, 0, 1)[None]
