import torch
import PIL.Image
import torchvision.transforms as T
import warnings
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
import os

# 忽略不必要的警告
warnings.filterwarnings("ignore", message=".*cutlassF.*")
warnings.filterwarnings("ignore", message=".*flshattF.*")
warnings.filterwarnings("ignore", message=".*tritonflashattF.*")
warnings.filterwarnings("ignore", message=".*smallkF.*")

# 检查CUDA是否可用
if not torch.cuda.is_available():
    print("错误: CUDA不可用，但模型需要GPU运行")
    exit(1)

device = torch.device('cuda')
print(f"使用设备: {device}")
print(f"GPU名称: {torch.cuda.get_device_name()}")

# 设置内存优化
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 加载模型并移动到GPU
try:
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    print("模型加载成功")
except Exception as e:
    print(f"模型加载失败: {e}")
    exit(1)

model = model.to(device).eval()
print(f"模型设备: {next(model.parameters()).device}")

# 图像预处理
transform = T.Compose([
    T.Resize(224),
    T.CenterCrop(224),
    T.ToTensor(),
])

def extract_and_visualize_features(image_path, output_dir="feature_visualizations"):
    """
    提取图像特征并生成可视化特征图
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 加载图像
        img = PIL.Image.open(image_path).convert('RGB')
        original_img = img.copy()
        
        # 应用预处理并移动到GPU
        x = transform(img).unsqueeze(0).to(device)
        
        print(f"输入张量形状: {x.shape}")
        print(f"输入张量设备: {x.device}")
        
        # 使用混合精度推理
        with torch.no_grad():
            if torch.cuda.is_bf16_supported():
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    features = model(x)
                print("使用bfloat16精度")
            else:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    features = model(x)
                print("使用float16精度")
        
        # 转换为float32
        features = features.float()
        print(f"特征向量形状: {features.shape}")
        
        # 保存原始特征向量
        feature_vector = features.squeeze().cpu().numpy()
        np.save(os.path.join(output_dir, "feature_vector.npy"), feature_vector)
        print(f"特征向量已保存: feature_vector.npy")
        
        # 可视化特征
        visualize_features(original_img, features, output_dir, image_path)
        
        return feature_vector
        
    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualize_features(original_img, features, output_dir, image_path):
    """
    生成特征可视化图像 - 修复了PCA错误
    """
    # 1. 保存原始图像
    original_img.save(os.path.join(output_dir, "original_image.jpg"))
    
    # 2. 创建特征分布图
    plt.figure(figsize=(15, 10))
    
    feature_data = features.squeeze().cpu().numpy()
    
    # 子图1: 原始图像
    plt.subplot(2, 3, 1)
    plt.imshow(original_img)
    plt.title("Original Image")
    plt.axis('off')
    
    # 子图2: 特征值分布直方图
    plt.subplot(2, 3, 2)
    plt.hist(feature_data, bins=50, alpha=0.7, color='blue')
    plt.title("Feature Value Distribution")
    plt.xlabel("Feature Value")
    plt.ylabel("Frequency")
    
    # 子图3: 特征维度重要性（前30维）
    plt.subplot(2, 3, 3)
    feature_magnitude = np.abs(feature_data)
    top_indices = np.argsort(feature_magnitude)[-30:][::-1]
    plt.bar(range(30), feature_magnitude[top_indices])
    plt.title("Top 30 Feature Dimensions")
    plt.xlabel("Feature Dimension Index")
    plt.ylabel("Absolute Value")
    plt.xticks(range(30), top_indices, rotation=45)
    
    # 子图4: 特征热力图（将384维特征重塑为可视化形式）
    plt.subplot(2, 3, 4)
    # 将384维特征重塑为 16x24 的热力图
    rows, cols = 16, 24
    if rows * cols == len(feature_data):
        heatmap = feature_data.reshape(rows, cols)
        im = plt.imshow(heatmap, cmap='viridis', aspect='auto')
        plt.title(f"Feature Heatmap ({rows}x{cols})")
        plt.colorbar(im)
    else:
        # 如果不能完美分割，使用一维可视化
        plt.plot(feature_magnitude)
        plt.title("Feature Magnitude Plot")
        plt.xlabel("Dimension")
        plt.ylabel("Absolute Value")
    
    # 子图5: 特征值排序图（替代PCA）
    plt.subplot(2, 3, 5)
    sorted_features = np.sort(feature_data)
    plt.plot(sorted_features, 'r-', linewidth=2)
    plt.title("Sorted Feature Values")
    plt.xlabel("Rank")
    plt.ylabel("Feature Value")
    plt.grid(True, alpha=0.3)
    
    # 子图6: 特征累积分布
    plt.subplot(2, 3, 6)
    cumulative_energy = np.cumsum(np.square(sorted_features[::-1])) / np.sum(np.square(feature_data))
    plt.plot(cumulative_energy, 'g-', linewidth=2)
    plt.title("Cumulative Energy Distribution")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Energy")
    plt.grid(True, alpha=0.3)
    # 标记95%能量点
    idx_95 = np.where(cumulative_energy >= 0.95)[0][0]
    plt.axvline(x=idx_95, color='red', linestyle='--', alpha=0.7)
    plt.text(idx_95, 0.5, f'95% at {idx_95} dims', rotation=90, va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_analysis.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"特征分析图已保存: feature_analysis.png")
    
    # 3. 生成额外的特征可视化
    generate_advanced_visualizations(feature_data, output_dir)
    
    # 4. 生成特征摘要报告
    generate_feature_report(features, output_dir)

def generate_advanced_visualizations(feature_data, output_dir):
    """
    生成高级特征可视化
    """
    # 可视化1: 2D特征投影（使用前两个维度）
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    # 使用前两个维度作为坐标
    if len(feature_data) >= 2:
        plt.scatter(feature_data[0], feature_data[1], s=100, c='red', alpha=0.7)
        plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
        plt.title("Feature Projection (First 2 Dims)")
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
    
    # 可视化2: 特征相关性矩阵（小块）
    plt.subplot(1, 3, 2)
    # 取前20个特征计算相关性
    n_features = min(20, len(feature_data))
    feature_subset = feature_data[:n_features].reshape(1, -1)
    correlation = np.corrcoef(feature_subset.T)
    im = plt.imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title(f"Feature Correlation (First {n_features} dims)")
    plt.colorbar(im)
    
    # 可视化3: 特征聚类热图
    plt.subplot(1, 3, 3)
    # 将特征重塑为更合理的形状进行可视化
    n_rows = 8
    n_cols = 48  # 8*48=384
    if n_rows * n_cols == len(feature_data):
        feature_matrix = feature_data.reshape(n_rows, n_cols)
        im = plt.imshow(feature_matrix, cmap='RdYlBu', aspect='auto')
        plt.title(f"Feature Matrix ({n_rows}x{n_cols})")
        plt.colorbar(im)
    else:
        # 使用滑动窗口可视化
        window_size = 32
        feature_windows = [feature_data[i:i+window_size] for i in range(0, len(feature_data), window_size)]
        if feature_windows:
            max_len = max(len(w) for w in feature_windows)
            padded_windows = [np.pad(w, (0, max_len - len(w)), mode='constant') for w in feature_windows]
            window_matrix = np.array(padded_windows)
            im = plt.imshow(window_matrix, cmap='RdYlBu', aspect='auto')
            plt.title(f"Feature Windows ({len(feature_windows)}x{window_size})")
            plt.colorbar(im)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "advanced_visualizations.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"高级可视化图已保存: advanced_visualizations.png")

def generate_feature_report(features, output_dir):
    """
    生成特征摘要报告
    """
    feature_data = features.squeeze().cpu().numpy()
    
    # 计算各种统计量
    abs_features = np.abs(feature_data)
    sorted_indices = np.argsort(abs_features)[::-1]
    
    report = f"""
    DINOv2 特征提取报告
    ===================
    
    基本信息:
    - 特征维度: {feature_data.shape[0]}
    - 特征值范围: [{feature_data.min():.6f}, {feature_data.max():.6f}]
    - 特征均值: {feature_data.mean():.6f}
    - 特征标准差: {feature_data.std():.6f}
    - 特征L2范数: {np.linalg.norm(feature_data):.6f}
    
    统计信息:
    - 正特征数量: {np.sum(feature_data > 0)}
    - 负特征数量: {np.sum(feature_data < 0)}
    - 零特征数量: {np.sum(feature_data == 0)}
    - 特征稀疏度: {np.sum(abs_features < 1e-6) / len(feature_data):.2%}
    
    重要维度分析:
    - 最大特征值: {feature_data.max():.6f} (维度 {np.argmax(feature_data)})
    - 最小特征值: {feature_data.min():.6f} (维度 {np.argmin(feature_data)})
    - 最大绝对值: {abs_features.max():.6f} (维度 {np.argmax(abs_features)})
    
    最重要的5个特征维度:
    """
    
    for i in range(5):
        idx = sorted_indices[i]
        report += f"    - 维度 {idx}: 值 = {feature_data[idx]:.6f}, 绝对值 = {abs_features[idx]:.6f}\n"
    
    # 能量集中度分析
    squared_sorted = np.sort(feature_data**2)[::-1]
    cumulative_energy = np.cumsum(squared_sorted) / np.sum(squared_sorted)
    
    report += f"""
    能量集中度分析:
    - 前10维包含 {cumulative_energy[9]:.2%} 的总能量
    - 前50维包含 {cumulative_energy[49]:.2%} 的总能量  
    - 前100维包含 {cumulative_energy[99]:.2%} 的总能量
    - 达到95%能量所需维度: {np.where(cumulative_energy >= 0.95)[0][0] + 1}
    - 达到99%能量所需维度: {np.where(cumulative_energy >= 0.99)[0][0] + 1}
    
    生成时间: {np.datetime64('now')}
    """
    
    with open(os.path.join(output_dir, "feature_report.txt"), "w") as f:
        f.write(report)
    
    print(f"特征报告已保存: feature_report.txt")

# 执行特征提取和可视化
if __name__ == "__main__":
    image_path = "xxx.png"  # 可以修改为您的图片路径
    
    if not os.path.exists(image_path):
        print(f"错误: 找不到图片文件 {image_path}")
        print("请确保图片文件存在，或修改 image_path 变量")
    else:
        print(f"开始处理图片: {image_path}")
        feature_vector = extract_and_visualize_features(image_path)
        
        if feature_vector is not None:
            print("\n" + "="*50)
            print("特征提取任务完成!")
            print("="*50)
            print("生成的文件:")
            print("- original_image.jpg: 原始图像")
            print("- feature_vector.npy: 原始特征向量 (384维)")
            print("- feature_analysis.png: 特征分析可视化")
            print("- advanced_visualizations.png: 高级特征可视化")
            print("- feature_report.txt: 特征统计报告")
            print(f"所有文件保存在: feature_visualizations/ 目录")
            print("="*50)