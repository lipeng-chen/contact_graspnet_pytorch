import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import clip
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 1. 初始化模型
device = "cuda" if torch.cuda.is_available() else "cpu"

# 加载SAM（分割模型）
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth").to(device)
mask_generator = SamAutomaticMaskGenerator(sam)

# 加载CLIP（语义分类模型）
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)

# 2. 图像预处理
image_path = "./example/rgb_20250512_144712_108.png"
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)



# 3. 生成分割掩码
masks = mask_generator.generate(image_rgb)

# 4. 为每个掩码区域添加语义标签
def get_semantic_label(image_patch):
    try:
        # 1. 转换为PIL Image
        from PIL import Image
        if image_patch.shape[-1] == 1:  # 如果是单通道
            image_patch = cv2.cvtColor(image_patch, cv2.COLOR_GRAY2RGB)
        image_patch_pil = Image.fromarray(image_patch)

        # 2. CLIP预处理
        image_input = clip_preprocess(image_patch_pil).unsqueeze(0).to(device)
        
        # 3. 定义分类标签（根据你的场景修改）
        text_labels = ["block", "table", "vehicle", "cube", "plane"]
        text_inputs = clip.tokenize(text_labels).to(device)
        
        # 4. 计算相似度
        with torch.no_grad():
            image_features = clip_model.encode_image(image_input)
            text_features = clip_model.encode_text(text_inputs)
            similarity = (image_features @ text_features.T).softmax(dim=-1)
            label_id = similarity.argmax().item()
        
        return text_labels[label_id]
    
    except Exception as e:
        print(f"Error processing patch: {e}")
        return "unknown"

# 5. 可视化结果
plt.figure(figsize=(12, 12))
plt.imshow(image_rgb)

for i, mask_data in enumerate(masks):
    mask = mask_data["segmentation"]
    
    # 提取掩码区域图像
    masked_image = image_rgb.copy()
    masked_image[~mask] = 0

    x, y, w, h = mask_data["bbox"]
    image_patch = masked_image[y:y+h, x:x+w]
    
    # 获取语义标签
    label = get_semantic_label(image_patch)
    
    # 绘制掩码边界和标签
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image_rgb, contours, -1, (0, 255, 0), 2)
    plt.text(x, y, f"{label}", color='red', fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

plt.axis('off')
plt.savefig("output.jpg", bbox_inches='tight')
plt.show()