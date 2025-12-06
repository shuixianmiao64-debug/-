import os
import glob
import time
import copy
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ================= 0. 全局配置中心 =================
CONFIG = {
    # 1. 路径设置 (请修改)
    "IMAGE_ROOT": r'C:\Users\yuki\Desktop\4536456\123\images', 
    "LABEL_ROOT": r'C:\Users\yuki\Desktop\4536456\123\annotation of images',  
    
    # 2. 训练参数
    "BATCH_SIZE": 16,        # 一次塞入多少张图片给显卡 (显存小就改小，如 8)
    "NUM_EPOCHS": 15,        # 训练多少轮 (CNN学得快，15轮通常够了)
    "LEARNING_RATE": 0.001,  # 学习率
    "IMG_SIZE": 224,         # ResNet 标准输入尺寸 (不要改)
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu" # 自动检测显卡
}
print(f"当前运行设备: {CONFIG['DEVICE']}")
# ===================================================

# ================= 1. 数据集加载与处理类 =================
class RetinopathyDataset(Dataset):
    """
    自定义 PyTorch 数据集：负责读取图片并返回 Tensor
    """
    def __init__(self, df, img_index, transform=None):
        self.df = df
        self.img_index = img_index
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # 获取文件名和标签
        fname = str(self.df.iloc[idx, 0]).strip()
        label = int(self.df.iloc[idx, 1]) # 假设第二列是标签
        
        # 补全后缀
        name_key = fname if fname.lower().endswith(('.tif', '.tiff')) else f"{fname}.tif"
        img_path = self.img_index.get(name_key)
        
        # 读取图片
        if img_path:
            # 使用 PIL 读取 (torchvision 默认支持 PIL)
            image = Image.open(img_path).convert('RGB')
        else:
            # 如果找不到图片，生成一张全黑图防止报错 (极少数情况)
            image = Image.new('RGB', (224, 224))
            
        # 应用预处理 (增强/归一化)
        if self.transform:
            image = self.transform(image)
            
        return image, label

class DataManager:
    """
    负责 Excel 读取和图片索引构建 (复用之前的稳健逻辑)
    """
    def __init__(self, img_root, label_root):
        self.img_root = img_root
        self.label_root = label_root
        self.img_index = {}

    def build_index(self):
        print(f"[Data] 正在递归扫描图片目录...")
        for root, _, files in os.walk(self.img_root):
            for file in files:
                if file.lower().endswith(('.tif', '.tiff')):
                    self.img_index[file] = os.path.join(root, file)
        print(f"[Data] 图片索引建立完成，共 {len(self.img_index)} 张。")

    def load_labels(self):
        print(f"[Data] 正在合并 Excel...")
        files = glob.glob(os.path.join(self.label_root, "*.xls*"))
        df_list = []
        for f in files:
            try:
                engine = 'xlrd' if f.lower().endswith('.xls') else 'openpyxl'
                df = pd.read_excel(f, engine=engine)
                df_list.append(df)
            except: pass
            
        if not df_list: raise ValueError("没有读取到 Excel")
        
        df_master = pd.concat(df_list, ignore_index=True)
        df_master.columns = df_master.columns.str.strip()
        return df_master

# ================= 2. 核心 CNN 模型训练逻辑 =================
def train_cnn_task(df_full, target_col, task_name):
    print(f"\n{'='*20}\n>>> 开始任务: {task_name}\n{'='*20}")
    
    # 1. 准备标签数据
    # 提取文件名列(假设是第0列)和目标列
    data_df = df_full.iloc[:, [0]].copy()
    
    # 根据任务处理标签
    if "二分类" in task_name:
        # 0 -> 0, >0 -> 1
        data_df['label'] = df_full[target_col].apply(lambda x: 0 if x == 0 else 1)
    else:
        # 多分类直接用数值
        data_df['label'] = df_full[target_col].astype(int)
        
    num_classes = len(data_df['label'].unique())
    print(f"类别数量: {num_classes} | 分布: {data_df['label'].value_counts().to_dict()}")

    # 2. 划分训练/验证集
    train_df, val_df = train_test_split(data_df, test_size=0.2, random_state=42, stratify=data_df['label'])

    # 3. 定义图像增强 (Data Augmentation) - 这就是 CNN 强大的秘诀
    train_transforms = transforms.Compose([
        transforms.Resize((CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'])),
        transforms.RandomHorizontalFlip(), # 随机水平翻转
        transforms.RandomRotation(15),     # 随机旋转 +/- 15度
        transforms.ColorJitter(brightness=0.1, contrast=0.1), # 随机调整亮度对比度
        transforms.ToTensor(),             # 转为 Tensor
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # ImageNet 标准归一化
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 4. 构建 DataLoader
    train_dataset = RetinopathyDataset(train_df, manager.img_index, train_transforms)
    val_dataset = RetinopathyDataset(val_df, manager.img_index, val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['BATCH_SIZE'], shuffle=False)

    # 5. 加载预训练模型 (ResNet18)
    # weights='DEFAULT' 表示使用 ImageNet 训练好的参数
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # 修改最后一层 (全连接层) 以适应我们的类别数
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(CONFIG['DEVICE'])

    # 6. 处理类别不平衡 (使用 Class Weights 替代 SMOTE)
    # 计算权重: 样本少的类权重高
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced', 
        classes=np.unique(train_df['label']), 
        y=train_df['label']
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(CONFIG['DEVICE'])
    
    criterion = nn.CrossEntropyLoss(weight=class_weights) # <--- 关键：把权重喂给损失函数
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['LEARNING_RATE'])

    # 7. 开始训练循环
    best_acc = 0.0
    
    for epoch in range(CONFIG['NUM_EPOCHS']):
        model.train() # 训练模式
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(CONFIG['DEVICE']), labels.to(CONFIG['DEVICE'])
            
            optimizer.zero_grad()       # 清空梯度
            outputs = model(inputs)     # 前向传播
            loss = criterion(outputs, labels) # 计算损失
            loss.backward()             # 反向传播
            optimizer.step()            # 更新参数
            
            running_loss += loss.item() * inputs.size(0)

        # 验证阶段
        model.eval() # 评估模式
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(CONFIG['DEVICE']), labels.to(CONFIG['DEVICE'])
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        
        epoch_acc = accuracy_score(val_true, val_preds)
        print(f"Epoch {epoch+1}/{CONFIG['NUM_EPOCHS']} | Loss: {running_loss/len(train_dataset):.4f} | Val Acc: {epoch_acc:.4f}")
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc

    # 8. 最终评估
    print("\n>>> 最终分类报告:")
    print(classification_report(val_true, val_preds, zero_division=0))

# ================= 3. 主程序入口 =================
if __name__ == "__main__":
    # 1. 准备数据
    manager = DataManager(CONFIG['IMAGE_ROOT'], CONFIG['LABEL_ROOT'])
    manager.build_index()
    try:
        df_master = manager.load_labels()
    except Exception as e:
        print(f"错误: {e}")
        exit()

    COL_GRADE = 'Retinopathy grade'
    COL_RISK = 'Risk of macular edema'
    
    if COL_GRADE not in df_master.columns:
        print("列名错误，请检查 Excel")
        exit()

    # 2. 执行四个任务
    # 任务 1: 病变二分类
    train_cnn_task(df_master, COL_GRADE, "1) 是否有病变 (二分类)")
    
    # 任务 2: 病变等级多分类
    train_cnn_task(df_master, COL_GRADE, "2) 病变等级 (多分类)")
    
    # 任务 3: 水肿二分类
    train_cnn_task(df_master, COL_RISK, "3) 黄斑水肿风险 (二分类)")
    
    # 任务 4: 水肿等级多分类
    train_cnn_task(df_master, COL_RISK, "4) 黄斑水肿程度 (多分类)")