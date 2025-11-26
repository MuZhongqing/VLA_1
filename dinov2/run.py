import torch
import PIL.Image
import torchvision.transforms as T
import warnings

# 忽略不必要的警告
warnings.filterwarnings("ignore", message=".*cutlassF.*")
warnings.filterwarnings("ignore", message=".*flshattF.*")
warnings.filterwarnings("ignore", message=".*tritonflashattF.*")
warnings.filterwarnings("ignore", message=".*smallkF.*")

# 检查CUDA是否可用
if not torch.cuda.is_available():
    print("错误: CUDA不可用，但模型需要GPU运行")
    print("请检查:")
    print("1. 是否安装了CUDA版本的PyTorch")
    print("2. 显卡驱动是否正常")
    print("3. 是否有可用的NVIDIA显卡")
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

# 将模型移动到GPU并使用混合精度
model = model.to(device).eval()

print(f"模型设备: {next(model.parameters()).device}")

# 图像预处理
transform = T.Compose([
    T.Resize(224),
    T.CenterCrop(224),
    T.ToTensor(),
])

try:
    # 加载图像
    img = PIL.Image.open("xxx.png").convert('RGB')
    
    # 应用预处理并移动到GPU
    x = transform(img).unsqueeze(0).to(device)
    
    print(f"输入张量形状: {x.shape}")
    print(f"输入张量设备: {x.device}")
    print(f"输入数据类型: {x.dtype}")
    
    # 使用混合精度推理来避免dtype警告
    with torch.no_grad():
        # 尝试使用bfloat16（如果支持）
        if torch.cuda.is_bf16_supported():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                feat = model(x)
            print("使用bfloat16精度")
        else:
            # 回退到fp16
            with torch.cuda.amp.autocast(dtype=torch.float16):
                feat = model(x)
            print("使用float16精度")
    
    print(f"特征向量形状: {feat.shape}")
    print(f"特征向量设备: {feat.device}")
    print(f"特征向量dtype: {feat.dtype}")
    
    # 转换为float32便于处理
    feat = feat.float()
    
    print("特征向量前10个值:", feat.squeeze()[:10].cpu().numpy())
    print("特征提取完成!")
    
except FileNotFoundError:
    print("错误: 找不到 xxx.png 文件")
    print("请确保当前目录下有 xxx.png 文件")
except Exception as e:
    print(f"处理过程中出错: {e}")
    import traceback
    traceback.print_exc()