
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import LOCAL_EPOCHS, LEARNING_RATE


def train_one_round(
    model: nn.Module,
    train_loader: DataLoader,
    device: str,
):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=1e-4,
    )

    total_loss = 0.0
    correct = total = 0

    for _epoch in range(LOCAL_EPOCHS):
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(data)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds   = outputs.argmax(dim=1)
            total  += labels.size(0)
            correct += preds.eq(labels).sum().item()

    avg_loss  = total_loss / (LOCAL_EPOCHS * len(train_loader))
    train_acc = 100.0 * correct / total
    return avg_loss, train_acc


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            preds   = model(data).argmax(dim=1)
            total  += labels.size(0)
            correct += preds.eq(labels).sum().item()

    return 100.0 * correct / total