from .pillars_backbone import PillarsBackbone
from .resnet_wrapper import ResNetFPN
from .base_bev_backbone import BaseBEVBackbone
from .pointpillars_backbone import PointPillarsBackbone

__all__ = {
    'PillarsBackbone': PillarsBackbone,
    'PointPillarsBackbone': PointPillarsBackbone,

    'ResNetFPN': ResNetFPN,
    'BaseBEVBackbone': BaseBEVBackbone,
}
