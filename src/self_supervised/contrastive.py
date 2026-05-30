import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
import copy


class MoCo(nn.Module):
    def __init__(
        self,
        base_encoder: nn.Module,
        dim: int = 128,
        K: int = 65536,
        m: float = 0.999,
        T: float = 0.07
    ):
        super().__init__()
        
        self.K = K
        self.m = m
        self.T = T
        
        self.encoder_q = base_encoder
        self.encoder_k = copy.deepcopy(base_encoder)
        
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        batch_size = keys.shape[0]
        
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0
        
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        
        self.queue_ptr[0] = ptr
    
    def forward(
        self,
        im_q: torch.Tensor,
        im_k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.encoder_q(im_q)
        q = F.normalize(q, dim=1)
        
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = self.encoder_k(im_k)
            k = F.normalize(k, dim=1)
        
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(im_q.device)
        
        self._dequeue_and_enqueue(k)
        
        return logits, labels, q


class SimCLR(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        projection_dim: int = 128,
        hidden_dim: int = 512,
        temperature: float = 0.5
    ):
        super().__init__()
        
        self.encoder = encoder
        self.temperature = temperature
        
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim)
        )
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = self.encoder(x1)
        h2 = self.encoder(x2)
        
        z1 = self.projection_head(h1)
        z2 = self.projection_head(h2)
        
        loss = self._nt_xent_loss(z1, z2)
        
        return loss, (z1, z2)
    
    def _nt_xent_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        batch_size = z1.shape[0]
        
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        representations = torch.cat([z1, z2], dim=0)
        similarity_matrix = F.cosine_similarity(
            representations.unsqueeze(1), representations.unsqueeze(0), dim=2
        )
        
        l_pos = torch.diag(similarity_matrix, batch_size)
        r_pos = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([l_pos, r_pos]).view(2 * batch_size, 1)
        
        mask = torch.ones((2 * batch_size, 2 * batch_size), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        
        negatives = similarity_matrix[mask].view(2 * batch_size, -1)
        
        logits = torch.cat([positives, negatives], dim=1)
        logits /= self.temperature
        
        labels = torch.zeros(2 * batch_size, dtype=torch.long).to(z1.device)
        
        loss = F.cross_entropy(logits, labels)
        
        return loss


class ContrastiveLearning(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        method: str = 'simclr',
        feature_dim: int = 256
    ):
        super().__init__()
        self.method = method
        self.feature_dim = feature_dim
        
        if method == 'simclr':
            self.model = SimCLR(encoder, hidden_dim=feature_dim)
        elif method == 'moco':
            self.model = MoCo(encoder, dim=feature_dim)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.method == 'simclr':
                features = self.model.encoder(x)
            else:
                features = self.model.encoder_q(x)
        return features


class AugmentationPipeline:
    def __init__(
        self,
        image_size: int = 224,
        strength: float = 1.0
    ):
        self.image_size = image_size
        self.strength = strength
    
    def __call__(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        x1 = self._augment(image)
        x2 = self._augment(image)
        
        return x1.squeeze(0), x2.squeeze(0)
    
    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        
        if torch.rand(1).item() < 0.8 * self.strength:
            brightness = 0.8 * self.strength
            contrast = 0.8 * self.strength
            saturation = 0.8 * self.strength
            hue = 0.2 * self.strength
            
            x = self._color_jitter(x, brightness, contrast, saturation, hue)
        
        if torch.rand(1).item() < 0.2 * self.strength:
            x = self._grayscale(x)
        
        if torch.rand(1).item() < 0.5 * self.strength:
            x = self._gaussian_blur(x)
        
        return x
    
    def _color_jitter(
        self,
        x: torch.Tensor,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float
    ) -> torch.Tensor:
        x = x * (1 + (torch.rand(1).item() * 2 - 1) * brightness)
        
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = mean + (x - mean) * (1 + (torch.rand(1).item() * 2 - 1) * contrast)
        
        gray = x.mean(dim=-3, keepdim=True)
        x = gray + (x - gray) * (1 + (torch.rand(1).item() * 2 - 1) * saturation)
        
        return torch.clamp(x, 0, 1)
    
    def _grayscale(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=-3, keepdim=True)
        return gray.expand_as(x)
    
    def _gaussian_blur(self, x: torch.Tensor, kernel_size: int = 7) -> torch.Tensor:
        sigma = 0.1 + torch.rand(1).item() * 2.0
        
        kernel = self._gaussian_kernel(kernel_size, sigma).to(x.device)
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(x.shape[1], 1, 1, 1)
        
        padding = kernel_size // 2
        return F.conv2d(x, kernel, padding=padding, groups=x.shape[1])
    
    def _gaussian_kernel(self, size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size).float() - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g.unsqueeze(0) * g.unsqueeze(1)
        return g / g.sum()
