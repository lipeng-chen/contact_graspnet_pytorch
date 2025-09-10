import cv2
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 初始化模型
sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"
device = "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
mask_generator = SamAutomaticMaskGenerator(sam)

# 加载图像并生成masks
# image = cv2.imread("clutter.jpg")
image = cv2.imread("./example/20250513-103805.jpg")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
masks = mask_generator.generate(image_rgb)


def visualize_masks_with_borders(image, masks, fill_alpha=0.5, border_color=(255, 255, 255), border_width=2):
    """
    可视化SAM分割结果：保留原图背景 + 半透明物体填充 + 独立边框
    
    参数:
        image: 原始图像 (RGB格式)
        masks: SAM输出的掩码列表
        fill_alpha: 物体填充透明度 (0-1)
        border_color: 边框颜色 (RGB格式)
        border_width: 边框宽度 (像素)
    """
    if len(masks) == 0:
        print("未检测到任何物体")
        return image

    # 1. 创建可视化图层
    h, w = image.shape[:2]
    color_fill = image.copy()  # 物体颜色填充层
    border_layer = np.zeros((h, w, 3), dtype=np.uint8)  # 边框层
    
    # 2. 按面积排序掩码（大物体优先）
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    
    for idx, mask_data in enumerate(sorted_masks):
        mask = mask_data['segmentation']
        
        # 生成视觉区分度高的颜色 (HSV色轮间隔)
        hue = (idx * 30) % 180
        fill_color = np.array([hue, 255, 255], dtype=np.uint8).reshape(1, 1, 3)
        fill_color = cv2.cvtColor(fill_color, cv2.COLOR_HSV2RGB)[0, 0]
        
        # 在填充层叠加物体颜色 (保留原图纹理)
        color_fill[mask] = cv2.addWeighted(
            color_fill[mask], 1 - fill_alpha,
            np.tile(fill_color, (np.sum(mask), 1)), fill_alpha,
            0
        )
        
        # 提取精确轮廓并绘制边框
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(
            border_layer, contours, -1, 
            color=border_color, 
            thickness=border_width,
            lineType=cv2.LINE_AA  # 抗锯齿线条
        )
    
    # 3. 合并所有图层
    result = cv2.addWeighted(color_fill, 0.9, border_layer, 1.0, 0)
    
    # 4. 显示结果
    plt.figure(figsize=(12, 12))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # 底层：原始图像
    plt.imshow(result, alpha=0.8)                      # 中层：物体颜色+边框
    plt.axis('off')
    plt.title("SAM Segmentation: Original Background + Color Fill + Borders")
    plt.show()
    
    return result

# 使用示例
result_image = visualize_masks_with_borders(
    image=image_rgb,
    masks=masks,
    fill_alpha=0.6,          # 物体填充60%不透明度
    border_color=(0, 0, 0),  # 黑色边框
    border_width=3           # 3像素宽
)



from IPython import embed

embed()