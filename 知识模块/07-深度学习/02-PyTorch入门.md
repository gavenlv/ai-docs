# 02 · PyTorch 入门

> **本章目标**：掌握 PyTorch 核心 API，能独立训练/保存/加载深度学习模型
> **前置要求**：完成本模块 01 章（深度学习基础）
> **预计时长**：1 周
> **配套代码**：`知识模块/07-深度学习/code/06-pytorch/`

---

## 1. 概念解析：PyTorch 是什么

PyTorch 是当前最主流的深度学习框架（PyTorch vs TensorFlow 的对比见文末）。它给你三样东西：

```mermaid
flowchart LR
    A[PyTorch 三大能力] --> B[Tensor<br/>GPU加速的 NumPy]
    A --> C[autograd<br/>自动求导<br/>反向传播全自动]
    A --> D[nn 模块<br/>现成网络层/损失/优化器]
```

**为什么你上章手写反向传播很重要**：你亲手算过，所以理解 PyTorch 的 `loss.backward()` 在背后干什么 —— 现在你可以放心"交给框架"。

### 安装

```powershell
conda activate aibase
# CPU 版（本阶段足够）
pip install torch torchvision
```

> GPU 版安装见官网 pytorch.org（根据你的 CUDA 版本选择命令）。本阶段 CPU 版完全够用。

---

## 2. Tensor：GPU 加速的"NumPy"

#### 双层次解析：Tensor（张量）

**专业解析**：Tensor 是 PyTorch 的核心数据结构，多维数组（标量=0 维、向量=1 维、矩阵=2 维、批量数据=更高维），支持 GPU 加速、自动求导（`requires_grad` 参与计算图）与广播机制，是深度学习所有运算的载体。形状（shape）、数据类型（dtype）、设备（device：CPU/GPU）是其三个基本属性。

**0 基础解析**：
- **是什么**：Tensor 是"装着数字的多层盒子"。一个数、一列数、一张表格、一个批次的图片，都能装进 Tensor 里。可以理解为 NumPy 数组的"深度加强版"。
- **为什么要有**：深度学习要同时算成千上万个数字（比如一整批图片），还要在 GPU 上并行算；普通 Python 列表太慢、NumPy 又不能自动求导。Tensor 同时解决"快"和"能自动算梯度"两个问题。
- **作用是什么**：所有数据（图片、文本、标签）进模型前都要转成 Tensor，模型内部的所有运算（矩阵乘、卷积、激活）都是 Tensor 运算——它就是"深度学习世界里的通用货币"。

```python
import torch

# 1. 创建 Tensor（用法与 NumPy 几乎一样）
a = torch.tensor([1, 2, 3])
b = torch.zeros((2, 3))
c = torch.randn(3, 3)                    # 标准正态
d = torch.arange(0, 10, 2)

# 2. 运算
x = torch.tensor([[1., 2.], [3., 4.]])
w = torch.tensor([[5., 6.], [7., 8.]])
print(x @ w)                             # 矩阵乘法（张量版）
print(x * w)                             # 逐元素乘法

# 3. NumPy 互转
import numpy as np
arr = np.array([1, 2, 3])
t = torch.from_numpy(arr)                # numpy → tensor
back = t.numpy()                         # tensor → numpy

# 4. 形状操作
print(x.shape)          # torch.Size([2, 2])
print(x.reshape(-1))    # 展平
print(x.T)              # 转置
```

### 与 NumPy 的关键差异：requires_grad

```python
# 需要被求导的 Tensor（模型参数都会设置）
w = torch.tensor([2.0, 3.0], requires_grad=True)
loss = (w ** 2).sum()        # loss = 2²+3² = 13
loss.backward()              # 自动反向传播！
print(w.grad)                # tensor([4., 6.])  ← 导数 2w 自动算出来了
```

> 这就是 `autograd`：你只管前向计算，梯度自动算好放在 `.grad`。

---

## 3. 自动求导（autograd）原理

```mermaid
flowchart LR
    A[定义计算图<br/>w → 运算 → loss] --> B[loss.backward<br/>自动反向传播]
    B --> C[每个叶子节点的梯度<br/>存入 .grad]
    C --> D[优化器更新参数]
```

- 每个 `Tensor` 记录**如何被算出来的**（计算图）
- `backward()` 沿计算图反向计算所有梯度（就是上章手写的反向传播）
- **重要**：每次 `backward()` 梯度会**累加**，所以每步训练要 `optimizer.zero_grad()` 清零

---

## 4. 核心组件：模型 / 数据 / 训练

### 4.1 用 nn.Module 定义模型

```python
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    """两层全连接网络：输入→隐藏(ReLU)→输出"""
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))      # 隐藏层 + ReLU
        x = self.fc2(x)              # 输出层（分类一般不加激活，交给损失函数）
        return x

model = MLP(input_size=784, hidden_size=128, num_classes=10)
print(model)
```

**记忆要点**：
- 模型继承 `nn.Module`，在 `__init__` 定义层，在 `forward` 定义前向逻辑
- 参数自动注册：`model.parameters()` 返回全部可学习参数
- 分类任务输出层**不加 Softmax**（交叉熵损失内置 Softmax，重复加会出问题）

### 4.2 数据集与 DataLoader

```python
from torch.utils.data import Dataset, DataLoader, random_split
import torch

class SimpleDataset(Dataset):
    """自定义数据集：必须实现 __len__ 和 __getitem__"""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = SimpleDataset(X, y)
train_ds, val_ds = random_split(dataset, [0.8, 0.2])

# DataLoader：自动打乱 + 分批 + 多进程加载
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

# 迭代取一批
for batch_x, batch_y in train_loader:
    print(batch_x.shape, batch_y.shape)   # (32, 特征数) (32,)
    break
```

### 4.3 标准训练循环（模板，必须背下来）

```python
import torch.optim as optim

model = MLP(input_size=784, hidden_size=128, num_classes=10)
criterion = nn.CrossEntropyLoss()          # 交叉熵（内置 Softmax）
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 5
for epoch in range(num_epochs):
    model.train()                          # 训练模式（启用 Dropout/BatchNorm）
    total_loss, correct, total = 0, 0, 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()              # 1. 梯度清零（重要！）
        outputs = model(X_batch)           # 2. 前向传播
        loss = criterion(outputs, y_batch) # 3. 算损失
        loss.backward()                    # 4. 反向传播
        optimizer.step()                   # 5. 更新参数

        total_loss += loss.item() * len(X_batch)
        correct += (outputs.argmax(dim=1) == y_batch).sum().item()
        total += len(y_batch)

    # 验证集评估
    model.eval()                           # 评估模式（关闭 Dropout）
    val_correct, val_total = 0, 0
    with torch.no_grad():                  # 不计算梯度，省内存
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            val_correct += (outputs.argmax(dim=1) == y_batch).sum().item()
            val_total += len(y_batch)

    print(f"epoch {epoch+1}: "
          f"train_loss={total_loss/total:.4f} train_acc={correct/total:.4f} "
          f"val_acc={val_correct/val_total:.4f}")
```

**训练循环五步口诀（面试必背）**：

```text
1. zero_grad  梯度清零
2. forward    前向传播
3. backward   反向传播
4. step       参数更新
5. （循环）
```

**train/eval 模式**：`model.train()` 启用 Dropout/BatchNorm；`model.eval()` 关闭（否则推理结果不稳定）。**别忘了切换！**

---

## 5. 实操：CIFAR-10 图像分类（完整项目）

> 第一个完整的深度学习项目：真实图像数据、含数据增强、GPU 支持、模型保存。

```python
"""
CIFAR-10 图像分类（完整流程）
运行环境：Python 3.10+，需要 torch torchvision
首次运行会自动下载数据集（约 170MB）
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)

# 1. 数据增强 + 加载（训练集增强、测试集只归一化）
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),            # 随机翻转（数据增强）
    transforms.RandomCrop(32, padding=4),         # 随机裁剪
    transforms.ToTensor(),                        # 图像→Tensor 0~1
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),  # 标准化
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

train_set = torchvision.datasets.CIFAR10(root="./data", train=True,
                                         download=True, transform=transform_train)
test_set = torchvision.datasets.CIFAR10(root="./data", train=False,
                                        download=True, transform=transform_test)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2)

classes = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")


# 2. 简单 CNN 模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 3通道→32
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 8x8
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


model = SimpleCNN().to(device)          # 移到 GPU/CPU
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


# 3. 训练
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


@torch.no_grad()                       # 装饰器：整个函数不计算梯度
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
    print(f"epoch {epoch+1}: loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

# 4. 保存与加载
torch.save(model.state_dict(), "cifar_model.pt")      # 推荐：只存参数
print("模型已保存")

model2 = SimpleCNN()                                   # 新模型
model2.load_state_dict(torch.load("cifar_model.pt", weights_only=True))
print("模型已加载，测试准确率:", evaluate(test_loader))
```

**预期输出**（CPU 训练 5 个 epoch 约 5~15 分钟）：

```text
使用设备: cpu
epoch 1: loss=1.7xxx train_acc=0.3xxx test_acc=0.45xx
epoch 3: loss=1.2xxx train_acc=0.5xxx test_acc=0.60xx
epoch 5: loss=1.0xxx train_acc=0.6xxx test_acc=0.65xx
```

> 简单 CNN 5 个 epoch 达到 ~65% 是正常水平（CIFAR-10 顶级模型 >95%）。你会逐渐理解"网络结构+训练时间+技巧"如何影响上限。

**动手扩展**：
1. 训练 15 个 epoch，观察 test_acc 是否还会提升
2. 去掉数据增强（RandomFlip/Crop），对比准确率（体验增强的价值）
3. 把 CNN 换成上一章的 MLP（输入展平为 3072），对比效果

---

## 6. GPU 使用（了解核心模式）

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型和数据都要 .to(device)
model = model.to(device)
images, labels = images.to(device), labels.to(device)

# 常见报错检查
print(torch.cuda.is_available())    # False = 没装GPU版torch或没有N卡
print(torch.cuda.get_device_name(0))
```

**没有本地 GPU 怎么办**：Colab 免费 GPU（`修改→笔记本设置→GPU`），把上面代码放进 Colab 直接跑。

---

## 7. 最佳实践

1. **`model.train()` / `model.eval()` 成对出现**，忘了切换是经典 bug
2. **`torch.no_grad()` 包住推理**，省内存提速
3. **`optimizer.zero_grad()` 每步必调**，否则梯度累加
4. **模型保存用 `state_dict`**（不存整个对象，跨版本兼容好）
5. **固定随机种子**：`torch.manual_seed(42)` 保证可复现
6. **先小规模调试**：1 个 batch 跑通再全量训练（快速发现维度/类型 bug）
7. **学习率是头号超参**：loss 不降先调 lr（`1e-3`→`1e-4`）

```python
def seed_everything(seed=42):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

---

## 8. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| `RuntimeError: Expected dtype long` | 标签类型错误 | `labels.long()` |
| 维度不匹配报错 | 输入形状不对 | `print(x.shape)` 逐层排查 |
| loss 一直不变 | 学习率太小/模型坏了 | 调 lr；检查 forward |
| loss 是 NaN | lr 太大 | 降低 lr |
| 推理结果与训练时不同 | 忘了 `model.eval()` | 加 eval 模式 |
| CUDA 不可用 | 未装 GPU 版/驱动问题 | Colab；或 CPU 跑 |
| 显存 OOM | batch 太大/模型太大 | 减小 batch_size |
| 下载数据集慢 | 网络 | 用国内镜像；或手动下载放 `./data` |

---

## 9. 适用与不适用场景：PyTorch vs TensorFlow

| 维度 | PyTorch | TensorFlow |
|------|---------|-----------|
| 上手难度 | 简单（Python 风格、动态图） | 较陡（Keras 简化但底层复杂） |
| 调试 | 像写 Python 一样调试 | 较难 |
| 学术界 | **绝对主流**（论文代码 90%+） | 较少 |
| 工业部署 | TorchServe/ONNX/转 C++ | TF Serving 成熟 |
| 大模型生态 | **Hugging Face 全系基于 PyTorch** | 较少 |
| 移动端 | 支持 | TFLite 略成熟 |

**结论**：2026 年的现实是 —— **学 PyTorch**。大模型时代（transformers、LoRA、vLLM）几乎全是 PyTorch 生态。

**PyTorch 适用**：学术研究、快速迭代、大模型微调、自定义模型
**PyTorch 不适用**：非 Python 环境（Java/Go 调用 → 用 ONNX 导出）；团队已深度绑定 TF 且无迁移意愿

---

## 10. 自测题与面试题

**动手自测**：

1. **用 PyTorch 重新实现上一章的环形二分类（MLP），对比 NumPy 版代码量**
   **答案**：定义 `nn.Sequential(nn.Linear(2,16), nn.ReLU(), nn.Linear(16,1))`，用 `BCEWithLogitsLoss` + Adam，数据生成同上一章。代码量约为 NumPy 版的 1/3：无需手写反向传播、无需手动更新参数（optimizer.step() 搞定）。
   【复习指引】回看本章"3. nn.Module 构建模型"与"5. 训练循环"小节。

2. **训练 MNIST（比 CIFAR 简单）到 95%+ 准确率**
   **答案**：`torchvision.datasets.MNIST`（灰度 28×28，10 类）→ 转 Tensor + 归一化 → 简单 CNN（2 层卷积 + 2 层全连接）→ Adam(lr=1e-3) 训练 5~10 epoch 即可达 99%。比 CIFAR-10 简单（黑白、无背景干扰），是入门验证首选。
   【复习指引】回看本章"4. Dataset/DataLoader"与"6. 实操：CIFAR-10"小节（把数据集换成 MNIST 即可）。

3. **实验不同学习率（1e-2/1e-3/1e-4）对收敛的影响**
   **答案**：同模型同数据只改 lr：1e-2 loss 剧烈震荡甚至发散（步长太大越过谷底）；1e-3 平滑下降收敛（典型首选）；1e-4 收敛极慢（epoch 数内学不到位）。结论：lr 数量级比精确值更重要，先试 1e-3 再上下调整。
   【复习指引】回看本章"5. 训练循环"与"7. 常见问题：学习率"小节。

4. **保存模型 → 新进程加载 → 推理，验证全流程**
   **答案**：训练后 `torch.save(model.state_dict(), "model.pt")`；新进程先**重新定义相同结构模型**，再 `model.load_state_dict(torch.load("model.pt"))`，`model.eval()` + `with torch.no_grad():` 推理。关键：state_dict 不含网络结构，必须手动重建结构。
   【复习指引】回看本章"5.4 模型保存加载"小节。

**面试延伸（中级必考）**：

- **autograd 的原理？backward() 后 .grad 在哪？**
  **答案**：autograd（自动微分）在每次前向传播时构建**计算图**（记录每个张量怎么来的，节点=张量、边=运算），`loss.backward()` 从 loss 沿计算图反向传播（链式法则）计算梯度，梯度存到每个**叶子张量**（requires_grad=True 的参数）的 `.grad` 属性里，供 `optimizer.step()` 更新。用 `with torch.no_grad():` 可关闭建图（推理时省内存）。
  【难度】中级　【考察点】自动微分　【复习指引】回看本章"2. autograd 自动求导"小节。

- **为什么每步要 zero_grad()？**
  **答案**：PyTorch 默认**累积梯度**：`backward()` 是把梯度累加到 `.grad` 上（不是覆盖）。如果不 `optimizer.zero_grad()` 清零，梯度会跨 batch 累积叠加，导致参数更新方向错误、loss 发散。所以标准循环每步先清零：`zero_grad() → forward → loss → backward → step()`。
  【难度】中级　【考察点】训练循环细节　【复习指引】回看本章"5.1 标准训练循环"小节。

- **model.train() 和 model.eval() 的区别？**
  **答案**：`train()` 切换到训练模式：启用 Dropout（随机丢弃）、BatchNorm 用**当前 batch** 统计量；`eval()` 切换到推理模式：关闭 Dropout、BatchNorm 用**训练累计的 running mean/var**。不切换会导致：eval 时还丢神经元（结果抖动）、BN 统计量失真。注意：`eval()` 不影响梯度计算，推理还要配 `no_grad()`。
  【难度】中级　【考察点】模式切换　【复习指引】回看本章"5.2 train/eval 模式"小节。

- **state_dict 是什么？为什么用它保存模型？**
  **答案**：state_dict 是模型的**参数字典**（每层名字→权重张量），只存"可学习参数 + 缓冲区（如 BN 的 running mean）"，不含网络结构、不含优化器状态。用它保存的好处：①文件小（只存参数）；②跨版本兼容好；③加载时必须先重建相同结构再 `load_state_dict`。需要断点续训时额外保存 `optimizer.state_dict()` 与 epoch。
  【难度】中级　【考察点】模型持久化　【复习指引】回看本章"5.4 模型保存加载"小节。

- **Dataset 和 DataLoader 的作用？**
  **答案**：Dataset 定义"数据从哪来、怎么取一条样本"（`__len__` 返回样本数、`__getitem__` 返回第 i 条数据，可内置 transform 做预处理/增强）；DataLoader 把 Dataset 包起来做**批处理**（batch 打包）、**shuffle 打乱**、**多进程并行加载**、**pin_memory 加速**。作用分离：Dataset 管"取数"，DataLoader 管"批量送数进模型"。
  【难度】中级　【考察点】数据管道　【复习指引】回看本章"4. Dataset/DataLoader 与数据增强"小节。

- **训练循环的五步是什么？**
  **答案**：①`optimizer.zero_grad()` 清空梯度；②`outputs = model(inputs)` 前向传播；③`loss = criterion(outputs, labels)` 算损失；④`loss.backward()` 反向传播算梯度；⑤`optimizer.step()` 更新参数。循环到所有 batch 结束为一个 epoch。附加上下文：每轮 eval 一次、保存最优模型。
  【难度】中级　【考察点】训练循环　【复习指引】回看本章"5.1 标准训练循环"小节。

- **PyTorch 和 TensorFlow 的取舍？**
  **答案**：PyTorch：动态计算图（调试直观、PyCharm 风格）、Pythonic（跟 NumPy 一致）、学术界主流（论文代码都是它）、生态（Hugging Face 基于 PyTorch）→ 推荐首选。TensorFlow/Keras：静态图（性能优化空间大，适合大规模生产部署）、TF Serving/TPU 生态成熟、工业界存量多。2025 年起 PyTorch 在工业部署也占主导（TorchServe/ONNX）。学习建议：主攻 PyTorch，了解 TF 历史即可。
  【难度】中级　【考察点】框架选型　【复习指引】回看本章"1. 为什么选 PyTorch"小节。

---

## 11. 本章小结

- Tensor = GPU 加速的 NumPy；autograd 自动求导（存梯度于 .grad）
- nn.Module 定义模型，nn.Linear/Conv2d 等现成层
- 标准训练循环五步：zero_grad → forward → backward → step → 循环
- train/eval 模式必须切换；推理包 no_grad；保存用 state_dict
- 已完成 CIFAR-10 完整 CNN 训练项目（含数据增强、GPU 支持）
- 大模型时代 PyTorch 是主流框架，务必熟练

下一章 [07-大语言模型与提示工程基础.md](./07-大语言模型与提示工程基础.md)，进入大模型的世界。
