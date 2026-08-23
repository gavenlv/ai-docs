"""
CIFAR-10 图像分类（PyTorch 完整流程：增强/训练/评估/保存/加载）
所属章节：07 模块 02 章（PyTorch入门）
运行环境：Python 3.10+
依赖：torch, torchvision（首次运行自动下载数据约 170MB）

运行：python cifar10.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


def main():
    # 数据
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(root="./data", train=True,
                                             download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False,
                                            download=True, transform=transform_test)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2)

    # 模型
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    def train_one_epoch():
        model.train()
        correct, total, running_loss = 0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(images)
        return running_loss / total, correct / total

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        correct, total = 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
        return correct / total

    print("开始训练...")
    for epoch in range(5):
        train_loss, train_acc = train_one_epoch()
        test_acc = evaluate(test_loader)
        print(f"epoch {epoch+1}: loss={train_loss:.4f} "
              f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    torch.save(model.state_dict(), "cifar_model.pt")
    print("模型已保存")

    model2 = SimpleCNN().to(device)
    model2.load_state_dict(torch.load("cifar_model.pt", weights_only=True))
    print("加载后测试准确率:", evaluate(test_loader))


if __name__ == "__main__":
    main()
