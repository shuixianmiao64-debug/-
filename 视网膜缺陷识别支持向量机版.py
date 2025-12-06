import os
import glob
import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.svm import SVC  # <--- 引入支持向量机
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
    # 1. 路径设置 (请修改这里)
    "IMAGE_ROOT": r'C:\Users\yuki\Desktop\4536456\123\images', 
    "LABEL_ROOT": r'C:\Users\yuki\Desktop\4536456\123\annotation of images',  
    
    # 2. 预处理参数
    "IMG_SIZE": (128, 128),
    "PCA_VARIANCE": 0.95, 
    
    # 3. SVM 模型参数
    "SVM_C": 1.0,           # 惩罚系数：越大越不允许犯错(易过拟合)，越小越宽容(易欠拟合)
    "SVM_KERNEL": 'rbf',    # 核函数：'rbf' (高斯核) 适合非线性数据，'linear' 适合线性数据
    "SVM_GAMMA": 'scale'    # 核函数系数：'scale' 是自动化计算，通常效果最好
}
# ===================================================

class DatasetLoader:
    """
    数据加载类 (保持不变，负责脏活累活)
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
                engine = 'xlrd' if f.lower().endswith('.xls') else 'openpyxl'
                df = pd.read_excel(f, engine=engine)
                df_list.append(df)
            except Exception as e:
                print(f"[Loader] 警告: 跳过文件 {os.path.basename(f)} - {e}")

        if not df_list:
            raise ValueError("所有 Excel 读取失败")
            
        df_master = pd.concat(df_list, ignore_index=True)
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
            name_key = fname_str if fname_str.lower().endswith(('.tif', '.tiff')) else f"{fname_str}.tif"
            
            full_path = self.img_index.get(name_key)
            if full_path:
                img = cv2.imread(full_path)
                if img is not None:
                    # 缩放 -> 灰度 -> 展平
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
    特征工程：SVM 对特征缩放极其敏感，必须做 Standardization
    """
    def __init__(self, variance_ratio):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=variance_ratio)
        
    def fit_transform(self, X):
        print("[Feature] 正在进行标准化 (SVM 必须步骤)...")
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"[Feature] 正在进行 PCA 降维...")
        X_pca = self.pca.fit_transform(X_scaled)
        
        print(f"[Feature] 降维完成: {X.shape[1]} -> {X_pca.shape[1]} 维")
        return X_pca

class SVMModelWithSMOTE:
    """
    集成 SMOTE 的支持向量机 (SVM) 模型
    """
    def __init__(self, C, kernel, gamma):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma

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
        
        if min_samples > 1:
            print(f"    正在执行 SMOTE (样本生成)...")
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

        # 4. 构建 SVM 分类器
        print(f"    正在训练 SVM (Kernel='{self.kernel}', C={self.C})...")
        # cache_size=1000 允许使用 1000MB 内存作为缓存，加快训练速度
        clf = SVC(
            C=self.C, 
            kernel=self.kernel, 
            gamma=self.gamma,
            cache_size=1000, 
            class_weight='balanced', # 额外的双重保险：让SVM自动增加少数类的权重
            random_state=42
        )
        
        clf.fit(X_train_bal, y_train_bal)
        
        # 5. 预测与评估
        print(f"    正在预测...")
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

    # Step 2: 特征工程 (Scaling + PCA)
    engineer = FeatureEngineer(CONFIG["PCA_VARIANCE"])
    X_features = engineer.fit_transform(X_raw)

    # Step 3: 检查列名
    COL_GRADE = 'Retinopathy grade'
    COL_RISK = 'Risk of macular edema'
    
    if COL_GRADE not in df_labels.columns or COL_RISK not in df_labels.columns:
        print(f"错误: 列名不匹配。Excel 现有列: {df_labels.columns.tolist()}")
        return

    # Step 4: 执行 SVM 训练
    model = SVMModelWithSMOTE(
        CONFIG["SVM_C"], 
        CONFIG["SVM_KERNEL"], 
        CONFIG["SVM_GAMMA"]
    )

    # --- 任务 1: 是否有病变 ---
    y1 = df_labels[COL_GRADE].apply(lambda x: 0 if x == 0 else 1).values
    model.run_task(X_features, y1, "1) 是否有病变")

    # --- 任务 2: 病变等级 ---
    y2 = df_labels[COL_GRADE].astype(int).values
    model.run_task(X_features, y2, "2) 病变等级")

    # --- 任务 3: 是否可能黄斑水肿 ---
    y3 = df_labels[COL_RISK].apply(lambda x: 0 if x == 0 else 1).values
    model.run_task(X_features, y3, "3) 是否可能黄斑水肿")

    # --- 任务 4: 黄斑水肿程度 ---
    y4 = df_labels[COL_RISK].astype(int).values
    model.run_task(X_features, y4, "4) 黄斑水肿程度")

if __name__ == "__main__":
    main()