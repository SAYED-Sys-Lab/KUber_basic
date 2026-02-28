
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import KD_TEMPERATURE, KD_ALPHA, KD_EPOCHS, LEARNING_RATE


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = KD_TEMPERATURE,
    alpha: float       = KD_ALPHA,
) -> torch.Tensor:
    ce_loss = F.cross_entropy(student_logits, labels)

    student_log_soft = F.log_softmax(student_logits / temperature, dim=1)
    teacher_soft     = F.softmax(teacher_logits     / temperature, dim=1)
    kd_loss = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean') \
              * (temperature ** 2)

    return alpha * ce_loss + (1.0 - alpha) * kd_loss


def apply_knowledge_distillation(
    student_model: nn.Module,
    teacher_model: nn.Module,
    train_loader:  DataLoader,
    device:        str,
    num_epochs:    int = KD_EPOCHS,
) -> nn.Module:
    teacher_model.eval()
    student_model.train()

    optimizer = torch.optim.SGD(
        student_model.parameters(),
        lr=LEARNING_RATE * 0.5,
        momentum=0.9,
    )

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher_model(data)

            student_logits = student_model(data)
            loss = distillation_loss(student_logits, teacher_logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg = epoch_loss / len(train_loader)
        print(f'    [KD] Epoch [{epoch+1}/{num_epochs}]  loss: {avg:.4f}')

    return student_model