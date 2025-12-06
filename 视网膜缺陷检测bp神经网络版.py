import os
import glob
import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier # <--- BP神经网络核心库
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# === 引入处理不平衡数据的库 ===
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    print("【严重错误】缺少 imbalanced-learn 库！")
    print("请务必在终端运行: pip install imbalanced-learn")
    exit()

# ================= 0. 全局配置中心 =================
CONFIG = {
    # 1. 请修改你的实际路径 (注意末尾的单引号)
    "IMAGE_ROOT": r'C:\Users\yuki\Desktop\4536456\123\images', 
    "LABEL_ROOT": r'C:\Users\yuki\Desktop\4536456\123\annotation of images',  
    
    # 2. 预处理参数
    "IMG_SIZE": (128, 128),
    "PCA_VARIANCE": 0.95,   # 保留95%特征，对BP网络至关重要，减少输入层压力
    
    # 3. BP神经网络参数
    "NN_HIDDEN_LAYERS": (100, 50), # 隐藏层结构：两层，分别100和50个神经元
    "MAX_ITER": 2000,              # 最大迭代次数 (由于数据变多了，增加迭代次数)
    "LEARNING_RATE": 0.001         # 初始学习率
}
# ===================================================

class DatasetLoader:
    """
    负责脏活累活：递归查找图片、合并Excel、清洗列名
    """
    def __init__(self, img_root, label_root, img_size):
        self.img_root = img_root
        self.label_root = label_root
        self.img_size = img_size
        self.img_index = {}

    def _build_image_index(self):
        print(f"[Loader] 正在递归扫描图片目录: {self.img_root} ...")
        if not os.path.exists(self.img_root):
            print(f"错误: 图片路径不存在")
            return
        # os.walk 递归查找所有子文件夹
        for root, _, files in os.walk(self.img_root):
            for file in files:
                if file.lower().endswith(('.tif', '.tiff')):
                    self.img_index[file] = os.path.join(root, file)
        print(f"[Loader] 索引建立完成，共发现 {len(self.img_index)} 张 TIF 图片。")

    def _load_and_merge_excels(self):
        print(f"[Loader] 正在扫描 Excel 文件夹...")
        if not os.path.exists(self.label_root):
            raise FileNotFoundError("Excel 路径不存在")

        files = glob.glob(os.path.join(self.label_root, "*.xls")) + \
                glob.glob(os.path.join(self.label_root, "*.xlsx"))
        
        if not files:
            raise FileNotFoundError("未找到 Excel 文件")

        df_list = []
        for f in files:
            try:
                # 智能选择引擎
                engine = 'xlrd' if f.lower().endswith('.xls') else 'openpyxl'
                df = pd.read_excel(f, engine=engine)
                df_list.append(df)
            except Exception as e:
                print(f"[Loader] 警告: 跳过文件 {os.path.basename(f)} - {e}")

        if not df_list:
            raise ValueError("所有 Excel 读取失败")
            
        df_master = pd.concat(df_list, ignore_index=True)
        # === 关键步骤：清洗列名（去除前后空格）===
        df_master.columns = df_master.columns.str.strip()
        return df_master

    def get_dataset(self):
        if not self.img_index:
            self._build_image_index()
        
        df_master = self._load_and_merge_excels()
        print(f"[Loader] 标签表合并完成，共 {len(df_master)} 条。")

        data = []
        valid_indices = []

        print("[Loader] 正在匹配图片与标签...")
        filenames = df_master.iloc[:, 0].values
        
        for idx, fname in enumerate(filenames):
            fname_str = str(fname).strip()
            # 智能补全后缀
            name_key = fname_str if fname_str.lower().endswith(('.tif', '.tiff')) else f"{fname_str}.tif"
            
            full_path = self.img_index.get(name_key)
            if full_path:
                img = cv2.imread(full_path)
                if img is not None:
                    # 预处理：缩放 -> 灰度 -> 展平
                    img = cv2.resize(img, self.img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    data.append(img.flatten())
                    valid_indices.append(idx)
        
        if not valid_indices:
            return np.array([]), pd.DataFrame()

        df_clean = df_master.iloc[valid_indices].reset_index(drop=True)
        return np.array(data), df_clean

class FeatureEngineer:
    """
    特征工程：标准化 + PCA降维
    """
    def __init__(self, variance_ratio):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=variance_ratio)
        
    def fit_transform(self, X):
        print("[Feature] 正在进行标准化 (对BP网络至关重要)...")
        # 神经网络对输入数值范围非常敏感，必须标准化到 N(0,1)
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"[Feature] 正在进行 PCA 降维...")
        X_pca = self.pca.fit_transform(X_scaled)
        
        print(f"[Feature] 降维完成: {X.shape[1]} -> {X_pca.shape[1]} 维")
        return X_pca

class BPNNModelWithSMOTE:
    """
    集成 SMOTE 的 BP 神经网络模型控制器
    """
    def __init__(self, hidden_layers, max_iter, learning_rate):
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.lr = learning_rate

    def run_task(self, X, y, task_name):
        # 1. 基础检查
        unique, counts = np.unique(y, return_counts=True)
        if len(unique) < 2:
            print(f"[{task_name}] 跳过: 类别单一。")
            return
        
        print(f"\n==========================================")
        print(f"任务: {task_name}")
        print(f"原始样本分布: {dict(zip(unique, counts))}")

        # 2. 划分数据集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. SMOTE 均衡化 (仅针对训练集)
        min_samples = np.min(np.unique(y_train, return_counts=True)[1])
        
        # 只有当每个类别的样本数大于1时，SMOTE才能工作
        if min_samples > 1:
            print(f"    正在执行 SMOTE (k_neighbors=1)...")
            # 这里的 k_neighbors=1 是为了防止某些极少样本类报错
            smote = SMOTE(k_neighbors=min(5, min_samples-1), random_state=42)
            try:
                X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
                u_bal, c_bal = np.unique(y_train_bal, return_counts=True)
                print(f"    平衡后训练集分布: {dict(zip(u_bal, c_bal))}")
            except Exception as e:
                print(f"    [警告] SMOTE 失败 ({e})，使用原始数据训练。")
                X_train_bal, y_train_bal = X_train, y_train
        else:
            print("    [警告] 样本极少，跳过 SMOTE。")
            X_train_bal, y_train_bal = X_train, y_train

        # 4. 配置 BP 神经网络
        print(f"    正在构建 BP 神经网络 {self.hidden_layers}...")
        clf = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            activation='relu',     # ReLU 解决梯度消失，训练更快
            solver='adam',         # Adam 优化器，自动调整学习率
            alpha=0.0001,          # L2 正则化项，防止过拟合
            batch_size='auto',
            learning_rate_init=self.lr,
            max_iter=self.max_iter,
            early_stopping=True,   # 开启早停：如果验证集分数不提升就停止
            validation_fraction=0.1, # 划出10%训练集作为验证集
            random_state=42
        )
        
        # 5. 训练
        clf.fit(X_train_bal, y_train_bal)
        
        # 6. 预测与评估
        print(f"    正在预测 (迭代次数: {clf.n_iter_})...")
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        print(f"    测试集准确率: {acc:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))

def main():
    # Step 1: 加载
    loader = DatasetLoader(CONFIG["IMAGE_ROOT"], CONFIG["LABEL_ROOT"], CONFIG["IMG_SIZE"])
    try:
        X_raw, df_labels = loader.get_dataset()
    except Exception as e:
        print(f"出错: {e}")
        return

    if len(X_raw) == 0:
        print("未加载到数据。")
        return

    # Step 2: 特征工程
    engineer = FeatureEngineer(CONFIG["PCA_VARIANCE"])
    X_features = engineer.fit_transform(X_raw)

    # Step 3: 检查列名
    COL_GRADE = 'Retinopathy grade'
    COL_RISK = 'Risk of macular edema'
    
    # 简单的容错检查
    if COL_GRADE not in df_labels.columns:
        print(f"警告: 找不到 '{COL_GRADE}'，尝试查找相似列...")
        # 可以在这里加模糊匹配逻辑，为了简单直接报错提示
    
    if COL_GRADE not in df_labels.columns or COL_RISK not in df_labels.columns:
        print(f"错误: 列名不匹配。Excel 现有列: {df_labels.columns.tolist()}")
        print(f"请确保Excel包含: '{COL_GRADE}' 和 '{COL_RISK}'")
        return

    # Step 4: 执行 BP 神经网络训练
    model = BPNNModelWithSMOTE(
        CONFIG["NN_HIDDEN_LAYERS"], 
        CONFIG["MAX_ITER"], 
        CONFIG["LEARNING_RATE"]
    )

    # --- 任务 1: 是否有病变 (二分类) ---
    y1 = df_labels[COL_GRADE].apply(lambda x: 0 if x == 0 else 1).values
    model.run_task(X_features, y1, "1) 是否有病变")

    # --- 任务 2: 病变等级 (多分类) ---
    y2 = df_labels[COL_GRADE].astype(int).values
    model.run_task(X_features, y2, "2) 病变等级")

    # --- 任务 3: 是否可能黄斑水肿 (二分类) ---
    y3 = df_labels[COL_RISK].apply(lambda x: 0 if x == 0 else 1).values
    model.run_task(X_features, y3, "3) 是否可能黄斑水肿")

    # --- 任务 4: 黄斑水肿程度 (多分类) ---
    y4 = df_labels[COL_RISK].astype(int).values
    model.run_task(X_features, y4, "4) 黄斑水肿程度")

if __name__ == "__main__":
    main()
    