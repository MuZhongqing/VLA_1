import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

# 加载图像
img = Image.open("./xxx.png").convert("RGB")
# img = Image.open("./assets/sa_v_dataset.jpg").convert("RGB")

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    # 设置图像
    predictor.set_image(img)
    
    # 获取图像尺寸
    width, height = img.size
    
    # 在图像中心创建一个点提示
    point_coords = np.array([[width//2, height//2]])
    point_labels = np.array([1])
    
    masks, scores, logits = predictor.predict(
        point_coords=point_coords, 
        point_labels=point_labels
    )
    
    # 可视化结果
    print(f"生成了 {len(masks)} 个掩码")
    print(f"置信度分数: {scores}")
    
    # 显示原始图像和分割结果
    plt.figure(figsize=(15, 5))
    
    # 原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis('off')
    
    # 最佳掩码
    best_mask_idx = np.argmax(scores)
    best_mask = masks[best_mask_idx]
    plt.subplot(1, 3, 2)
    plt.imshow(best_mask, cmap='gray')
    plt.title(f"Best Mask (Score: {scores[best_mask_idx]:.3f})")
    plt.axis('off')
    
    # 叠加显示
    plt.subplot(1, 3, 3)
    plt.imshow(img)
    plt.imshow(best_mask, alpha=0.5, cmap='viridis')
    plt.title("Overlay")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 保存结果
    result_img = Image.fromarray((best_mask * 255).astype(np.uint8))
    result_img.save("segmentation_result.png")
    print("结果已保存为 segmentation_result.png")