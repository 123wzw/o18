import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np

from src.nerf.model import PositionalEncoding, NeRF


class SharedNeRFEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 8,
        skip_layers: Tuple[int] = (4,),
        num_freqs_xyz: int = 10,
        num_freqs_dir: int = 4
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.skip_layers = skip_layers
        
        self.xyz_encoding = PositionalEncoding(num_freqs_xyz)
        self.dir_encoding = PositionalEncoding(num_freqs_dir)
        
        xyz_dim = input_dim * 2 * num_freqs_xyz
        
        self.encoder_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer = nn.Linear(xyz_dim, hidden_dim)
            elif i in skip_layers:
                layer = nn.Linear(hidden_dim + xyz_dim, hidden_dim)
            else:
                layer = nn.Linear(hidden_dim, hidden_dim)
            self.encoder_layers.append(layer)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
    
    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        xyz_encoded = self.xyz_encoding(xyz)
        x = xyz_encoded
        
        for i, layer in enumerate(self.encoder_layers):
            x = layer(x)
            x = F.relu(x)
            if i in self.skip_layers:
                x = torch.cat([x, xyz_encoded], dim=-1)
        
        return x


class DefectDetectionHead(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 256,
        hidden_dim: int = 128,
        num_defect_types: int = 9
    ):
        super().__init__()
        self.num_defect_types = num_defect_types
        
        self.classifier = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_defect_types)
        )
        
        self.severity_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.localization_head = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        class_logits = self.classifier(features)
        severity = self.severity_head(features)
        bbox = self.localization_head(features)
        
        return {
            'class_logits': class_logits,
            'severity': severity,
            'bbox': bbox
        }


class RGBReconstructionHead(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 256,
        hidden_dim: int = 128,
        num_freqs_dir: int = 4
    ):
        super().__init__()
        self.dir_encoding = PositionalEncoding(num_freqs_dir)
        dir_dim = 3 * 2 * num_freqs_dir
        
        self.rgb_head = nn.Sequential(
            nn.Linear(encoder_dim + dir_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor, viewdirs: torch.Tensor) -> torch.Tensor:
        dir_encoded = self.dir_encoding(viewdirs)
        x = torch.cat([features, dir_encoded], dim=-1)
        return self.rgb_head(x)


class DensityHead(nn.Module):
    def __init__(self, encoder_dim: int = 256):
        super().__init__()
        self.sigma_head = nn.Linear(encoder_dim, 1)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.relu(self.sigma_head(features))


class MultiTaskNeRF(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 8,
        num_defect_types: int = 9,
        num_freqs_xyz: int = 10,
        num_freqs_dir: int = 4
    ):
        super().__init__()
        
        self.shared_encoder = SharedNeRFEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_freqs_xyz=num_freqs_xyz,
            num_freqs_dir=num_freqs_dir
        )
        
        self.rgb_head = RGBReconstructionHead(
            encoder_dim=hidden_dim,
            num_freqs_dir=num_freqs_dir
        )
        
        self.density_head = DensityHead(encoder_dim=hidden_dim)
        
        self.defect_head = DefectDetectionHead(
            encoder_dim=hidden_dim,
            num_defect_types=num_defect_types
        )
    
    def forward(
        self,
        xyz: torch.Tensor,
        viewdirs: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        features = self.shared_encoder(xyz)
        
        outputs = {}
        
        if viewdirs is not None:
            outputs['rgb'] = self.rgb_head(features, viewdirs)
        
        outputs['sigma'] = self.density_head(features)
        
        outputs['defect'] = self.defect_head(features)
        
        if return_features:
            outputs['features'] = features
        
        return outputs
    
    def get_encoder_params(self):
        return self.shared_encoder.parameters()
    
    def get_defect_head_params(self):
        return self.defect_head.parameters()
    
    def get_nerf_params(self):
        return list(self.rgb_head.parameters()) + list(self.density_head.parameters())
    
    def freeze_encoder(self):
        for param in self.shared_encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        for param in self.shared_encoder.parameters():
            param.requires_grad = True


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        lambda_rgb: float = 1.0,
        lambda_sigma: float = 0.1,
        lambda_defect_cls: float = 1.0,
        lambda_defect_sev: float = 0.5,
        lambda_defect_bbox: float = 0.3
    ):
        super().__init__()
        self.lambda_rgb = lambda_rgb
        self.lambda_sigma = lambda_sigma
        self.lambda_defect_cls = lambda_defect_cls
        self.lambda_defect_sev = lambda_defect_sev
        self.lambda_defect_bbox = lambda_defect_bbox
        
        self.rgb_criterion = nn.MSELoss()
        self.sigma_criterion = nn.MSELoss()
        self.defect_cls_criterion = nn.CrossEntropyLoss()
        self.defect_sev_criterion = nn.MSELoss()
        self.defect_bbox_criterion = nn.SmoothL1Loss()
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_dict = {}
        total_loss = 0.0
        
        if 'rgb' in outputs and 'rgb_target' in targets:
            rgb_loss = self.rgb_criterion(outputs['rgb'], targets['rgb_target'])
            loss_dict['rgb'] = rgb_loss.item()
            total_loss += self.lambda_rgb * rgb_loss
        
        if 'sigma' in outputs and 'sigma_target' in targets:
            sigma_loss = self.sigma_criterion(outputs['sigma'], targets['sigma_target'])
            loss_dict['sigma'] = sigma_loss.item()
            total_loss += self.lambda_sigma * sigma_loss
        
        if 'defect' in outputs and 'defect_target' in targets:
            defect_output = outputs['defect']
            defect_target = targets['defect_target']
            
            cls_loss = self.defect_cls_criterion(
                defect_output['class_logits'], defect_target['class_labels']
            )
            loss_dict['defect_cls'] = cls_loss.item()
            total_loss += self.lambda_defect_cls * cls_loss
            
            sev_loss = self.defect_sev_criterion(
                defect_output['severity'], defect_target['severity'].unsqueeze(-1)
            )
            loss_dict['defect_sev'] = sev_loss.item()
            total_loss += self.lambda_defect_sev * sev_loss
            
            bbox_loss = self.defect_bbox_criterion(
                defect_output['bbox'], defect_target['bbox']
            )
            loss_dict['defect_bbox'] = bbox_loss.item()
            total_loss += self.lambda_defect_bbox * bbox_loss
        
        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        
        return total_loss, loss_dict


class MultiTaskTrainer:
    def __init__(
        self,
        model: MultiTaskNeRF,
        device: str = 'cuda',
        lr_encoder: float = 1e-4,
        lr_heads: float = 5e-4
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        
        self.optimizer_encoder = torch.optim.Adam(
            model.get_encoder_params(), lr=lr_encoder
        )
        self.optimizer_heads = torch.optim.Adam(
            list(model.get_nerf_params()) + list(model.get_defect_head_params()),
            lr=lr_heads
        )
        
        self.criterion = MultiTaskLoss()
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer_encoder, step_size=100, gamma=0.5
        )
    
    def train_step(
        self,
        xyz: torch.Tensor,
        viewdirs: torch.Tensor,
        targets: Dict[str, torch.Tensor],
        freeze_encoder: bool = False
    ) -> Dict[str, float]:
        self.model.train()
        
        if freeze_encoder:
            self.model.freeze_encoder()
        else:
            self.model.unfreeze_encoder()
        
        xyz = xyz.to(self.device)
        viewdirs = viewdirs.to(self.device)
        targets = {k: v.to(self.device) for k, v in targets.items()}
        
        self.optimizer_encoder.zero_grad()
        self.optimizer_heads.zero_grad()
        
        outputs = self.model(xyz, viewdirs)
        
        loss, loss_dict = self.criterion(outputs, targets)
        
        loss.backward()
        
        if not freeze_encoder:
            self.optimizer_encoder.step()
        self.optimizer_heads.step()
        
        return loss_dict
    
    def train_defect_only(
        self,
        features: torch.Tensor,
        defect_targets: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        self.model.train()
        self.model.freeze_encoder()
        
        features = features.to(self.device)
        defect_targets = {k: v.to(self.device) for k, v in defect_targets.items()}
        
        self.optimizer_heads.zero_grad()
        
        defect_output = self.model.defect_head(features)
        
        cls_loss = F.cross_entropy(defect_output['class_logits'], defect_targets['class_labels'])
        sev_loss = F.mse_loss(defect_output['severity'], defect_targets['severity'].unsqueeze(-1))
        
        total_loss = cls_loss + 0.5 * sev_loss
        
        total_loss.backward()
        self.optimizer_heads.step()
        
        return {
            'defect_cls': cls_loss.item(),
            'defect_sev': sev_loss.item(),
            'total': total_loss.item()
        }
    
    def predict_defect(
        self,
        xyz: torch.Tensor,
        return_probs: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        
        with torch.no_grad():
            xyz = xyz.to(self.device)
            features = self.model.shared_encoder(xyz)
            defect_output = self.model.defect_head(features)
            
            class_logits = defect_output['class_logits']
            if return_probs:
                class_probs = F.softmax(class_logits, dim=-1)
                return class_probs, defect_output['severity']
            else:
                return class_logits.argmax(dim=-1), defect_output['severity']
