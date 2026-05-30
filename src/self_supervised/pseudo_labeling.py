import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
from dataclasses import dataclass
from collections import deque


@dataclass
class PseudoLabel:
    image: torch.Tensor
    label: torch.Tensor
    confidence: float
    defect_type: int
    bbox: Optional[Tuple[int, int, int, int]] = None


class PseudoLabeler:
    def __init__(
        self,
        model: nn.Module,
        confidence_threshold: float = 0.8,
        max_pseudo_labels: int = 10000,
        device: str = 'cuda'
    ):
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.max_pseudo_labels = max_pseudo_labels
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.pseudo_labels: deque = deque(maxlen=max_pseudo_labels)
        self.label_statistics = {
            'total_generated': 0,
            'per_class': {},
            'avg_confidence': 0.0
        }
    
    def generate_pseudo_labels(
        self,
        unlabeled_images: torch.Tensor,
        return_labels: bool = False
    ) -> List[PseudoLabel]:
        self.model.eval()
        
        new_pseudo_labels = []
        
        with torch.no_grad():
            images = unlabeled_images.to(self.device)
            outputs = self.model(images)
            
            if isinstance(outputs, dict):
                class_logits = outputs['defect']['class_logits']
                bbox_pred = outputs['defect']['bbox']
            else:
                class_logits = outputs
            
            probs = F.softmax(class_logits, dim=-1)
            confidences, pred_labels = torch.max(probs, dim=-1)
            
            for i in range(len(images)):
                confidence = confidences[i].item()
                label = pred_labels[i].item()
                
                if confidence >= self.confidence_threshold:
                    pseudo_label = PseudoLabel(
                        image=images[i].cpu(),
                        label=torch.tensor(label),
                        confidence=confidence,
                        defect_type=label,
                        bbox=bbox_pred[i].cpu().numpy() if 'bbox_pred' in locals() else None
                    )
                    
                    new_pseudo_labels.append(pseudo_label)
                    self.pseudo_labels.append(pseudo_label)
                    
                    self.label_statistics['total_generated'] += 1
                    self.label_statistics['per_class'][label] = \
                        self.label_statistics['per_class'].get(label, 0) + 1
        
        if len(self.pseudo_labels) > 0:
            self.label_statistics['avg_confidence'] = np.mean(
                [pl.confidence for pl in self.pseudo_labels]
            )
        
        return new_pseudo_labels if return_labels else []
    
    def get_labeled_dataset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.pseudo_labels) == 0:
            return torch.empty(0), torch.empty(0)
        
        images = torch.stack([pl.image for pl in self.pseudo_labels])
        labels = torch.stack([pl.label for pl in self.pseudo_labels])
        
        return images, labels
    
    def get_statistics(self) -> Dict:
        return self.label_statistics.copy()
    
    def clear(self):
        self.pseudo_labels.clear()
        self.label_statistics = {
            'total_generated': 0,
            'per_class': {},
            'avg_confidence': 0.0
        }


class SelfTraining:
    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: Optional[nn.Module] = None,
        device: str = 'cuda',
        alpha: float = 0.999,
        temperature: float = 1.0,
        confidence_threshold: float = 0.7
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.student = student_model.to(self.device)
        
        if teacher_model is None:
            self.teacher = self._copy_model(student_model)
        else:
            self.teacher = teacher_model.to(self.device)
        
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        self.alpha = alpha
        self.temperature = temperature
        self.confidence_threshold = confidence_threshold
        
        self.pseudo_labeler = PseudoLabeler(
            self.teacher,
            confidence_threshold=confidence_threshold,
            device=device
        )
    
    def _copy_model(self, model: nn.Module) -> nn.Module:
        import copy
        return copy.deepcopy(model)
    
    def update_teacher(self):
        for t_param, s_param in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            t_param.data = t_param.data * self.alpha + s_param.data * (1 - self.alpha)
    
    def generate_soft_labels(
        self,
        images: torch.Tensor
    ) -> torch.Tensor:
        self.teacher.eval()
        
        with torch.no_grad():
            images = images.to(self.device)
            outputs = self.teacher(images)
            
            if isinstance(outputs, dict):
                logits = outputs['defect']['class_logits']
            else:
                logits = outputs
            
            soft_labels = F.softmax(logits / self.temperature, dim=-1)
        
        return soft_labels
    
    def self_training_step(
        self,
        unlabeled_images: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        lambda_consistency: float = 1.0
    ) -> Dict[str, float]:
        self.student.train()
        self.teacher.eval()
        
        images = unlabeled_images.to(self.device)
        
        with torch.no_grad():
            teacher_outputs = self.teacher(images)
            if isinstance(teacher_outputs, dict):
                teacher_logits = teacher_outputs['defect']['class_logits']
            else:
                teacher_logits = teacher_outputs
            
            teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        student_outputs = self.student(images)
        if isinstance(student_outputs, dict):
            student_logits = student_outputs['defect']['class_logits']
        else:
            student_logits = student_outputs
        
        mask = (teacher_probs.max(dim=-1)[0] >= self.confidence_threshold).float()
        
        student_probs = F.log_softmax(student_logits, dim=-1)
        consistency_loss = -(teacher_probs * student_probs).sum(dim=-1)
        consistency_loss = (consistency_loss * mask).mean() / (mask.mean() + 1e-8)
        
        total_loss = lambda_consistency * consistency_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        self.update_teacher()
        
        return {
            'consistency_loss': consistency_loss.item(),
            'total_loss': total_loss.item(),
            'mask_ratio': mask.mean().item()
        }
    
    def supervised_training_step(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module = nn.CrossEntropyLoss()
    ) -> Dict[str, float]:
        self.student.train()
        
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self.student(images)
        if isinstance(outputs, dict):
            logits = outputs['defect']['class_logits']
        else:
            logits = outputs
        
        loss = criterion(logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        self.update_teacher()
        
        return {'supervised_loss': loss.item()}
    
    def get_teacher_model(self) -> nn.Module:
        return self.teacher
    
    def get_student_model(self) -> nn.Module:
        return self.student


class MeanTeacher(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        alpha: float = 0.999,
        device: str = 'cuda'
    ):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.student = model.to(self.device)
        self.teacher = self._copy_model(model).to(self.device)
        
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        self.alpha = alpha
    
    def _copy_model(self, model: nn.Module) -> nn.Module:
        import copy
        return copy.deepcopy(model)
    
    def update_teacher(self, global_step: int = None):
        alpha = self.alpha
        if global_step is not None:
            alpha = min(1 - 1 / (global_step + 1), alpha)
        
        for t_param, s_param in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            t_param.data = alpha * t_param.data + (1 - alpha) * s_param.data
    
    def forward(
        self,
        x: torch.Tensor,
        use_teacher: bool = False
    ) -> torch.Tensor:
        if use_teacher:
            return self.teacher(x)
        else:
            return self.student(x)
    
    def consistency_loss(
        self,
        student_out: torch.Tensor,
        teacher_out: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        loss = F.mse_loss(student_out, teacher_out, reduction='none')
        loss = loss.mean(dim=-1)
        
        if mask is not None:
            loss = (loss * mask).mean() / (mask.mean() + 1e-8)
        else:
            loss = loss.mean()
        
        return loss
