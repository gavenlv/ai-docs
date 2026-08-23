"""02-中级 · 第 1 章配套代码：ResNet18 迁移学习猫狗分类
运行前准备：
  - pip install torch torchvision
  - 数据目录结构：
      data/train/cat/*.jpg
      data/train/dog/*.jpg
      data/val/cat/*.jpg
      data/val/dog/*.jpg
  可用 Kaggle 猫狗数据集（Cat and Dog，25000 张），或自己准备几十张图片。
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# 1. 数据增强 + 归一化（ImageNet 统计量）
transform_train = T.Compose([
    T.RandomResizedCrop(224), T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
transform_val = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 2. 加载数据
train_ds = ImageFolder("data/train", transform=transform_train)
val_ds = ImageFolder("data/val", transform=transform_val)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)

# 3. 加载预训练 ResNet18，替换分类头
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

# 4. 冻结主干，只训练新分类头
for p in model.parameters():
    p.requires_grad = False
for p in model.fc.parameters():
    p.requires_grad = True

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

# 5. 训练
for epoch in range(5):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total += y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        loss_sum += loss.item()
    print(f"epoch {epoch}: train acc = {correct/total:.4f}, loss = {loss_sum/len(train_dl):.4f}")

# 6. 验证
model.eval()
total, correct = 0, 0
with torch.no_grad():
    for x, y in val_dl:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total += y.size(0)
        correct += (out.argmax(1) == y).sum().item()
print(f"val acc = {correct/total:.4f}")

torch.save(model.state_dict(), "catdog_resnet18.pt")
print("模型已保存 catdog_resnet18.pt")
