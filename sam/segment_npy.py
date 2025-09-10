import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import os
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from collections import defaultdict

class NPYSegmenter:
    def __init__(self, model_type="vit_h", checkpoint="sam_vit_h_4b8939.pth", device="cuda"):
        """初始化SAM模型"""
        self.model_type = model_type
        self.checkpoint = checkpoint
        self.device = device
        self.mask_generator = self._init_sam()
        self.mask_info = []  # 存储所有掩码的信息
    
    def _init_sam(self):
        """加载SAM模型和自动掩码生成器"""
        sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
        sam.to(device=self.device)
        return SamAutomaticMaskGenerator(sam)
    
    def load_npy_data(self, file_path):
        """加载NPY文件数据"""
        data = np.load(file_path, allow_pickle=True).item()
        self.rgb = data['rgb']  # 原始BGR格式
        self.depth = data['depth']
        self.K = data['K']
        self.file_path = file_path
        return self.rgb, self.depth, self.K
    
    def generate_segmentation(self):
        """生成分割掩码并打印详细信息"""
        # 确保RGB数据是uint8类型
        if self.rgb.dtype != np.uint8:
            rgb_uint8 = self.rgb.astype(np.uint8)
        else:
            rgb_uint8 = self.rgb
            
        # 模型处理时需要RGB格式
        rgb_image = cv2.cvtColor(rgb_uint8, cv2.COLOR_BGR2RGB)
        
        # 生成所有掩码
        masks = self.mask_generator.generate(rgb_image)
        
        # 创建与depth相同shape的seg矩阵
        seg = np.zeros_like(self.depth, dtype=np.uint8)
        
        # 清空之前的掩码信息
        self.mask_info = []
        
        # 为每个检测到的物体分配一个唯一的ID并收集信息
        for idx, mask in enumerate(masks, start=1):
            seg[mask['segmentation']] = idx
            self.mask_info.append({
                'id': idx,
                'area': mask['area'],
                'score': mask['predicted_iou'],
                'bbox': mask['bbox']
            })
            
        self.seg = seg
        
        # 打印所有掩码信息
        self._print_mask_info()
        
        return seg
    
    def _print_mask_info(self):
        """打印所有掩码的详细信息"""
        print("\n=== 掩码详细信息 ===")
        print(f"共检测到 {len(self.mask_info)} 个物体")
        
        # 按面积降序排序
        sorted_masks = sorted(self.mask_info, key=lambda x: x['area'], reverse=True)
        
        # 打印每个掩码的信息
        for mask in sorted_masks:
            print(f"Mask {mask['id']:3d}: Area = {mask['area']:6d} pixels, "
                  f"Score = {mask['score']:.2f}, "
                  f"BBox = {mask['bbox']}")
        
        # 打印统计信息
        self._print_statistics()
    
    def _print_statistics(self):
        """打印统计信息"""
        if not self.mask_info:
            return
            
        areas = [m['area'] for m in self.mask_info]
        scores = [m['score'] for m in self.mask_info]
        
        print("\n=== 统计信息 ===")
        print(f"总掩码面积: {sum(areas):,} 像素")
        print(f"平均面积: {np.mean(areas):.1f} ± {np.std(areas):.1f} 像素")
        print(f"最大面积: {max(areas):,} 像素 (Mask {max(self.mask_info, key=lambda x: x['area'])['id']})")
        print(f"最小面积: {min(areas):,} 像素 (Mask {min(self.mask_info, key=lambda x: x['area'])['id']})")
        print(f"平均置信度: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
        print(f"最高置信度: {max(scores):.3f} (Mask {max(self.mask_info, key=lambda x: x['score'])['id']})")
        print(f"最低置信度: {min(scores):.3f} (Mask {min(self.mask_info, key=lambda x: x['score'])['id']})")
    
    def save_results(self, output_path=None):
        """保存结果到新的NPY文件"""
        if output_path is None:
            dir_path = os.path.dirname(self.file_path)
            file_name = os.path.basename(self.file_path)
            output_path = os.path.join(dir_path, f"seg_{file_name}")
        
        result = {
            'rgb': self.rgb,  # 保持BGR格式
            'depth': self.depth,
            'K': self.K,
            'seg': self.seg,
        }
        
        np.save(output_path, result)
        print(f"\n结果已保存到: {output_path}")
        return output_path
    
    def visualize(self, random_color=True):
        """可视化结果，使用BGR格式显示原始图像"""
        # 确保RGB数据是uint8类型
        if self.rgb.dtype != np.uint8:
            rgb_uint8 = self.rgb.astype(np.uint8)
        else:
            rgb_uint8 = self.rgb
        
        # 创建可视化图像
        plt.figure(figsize=(18, 6))
        
        # 显示原始BGR图像 (不需要转换)
        plt.subplot(1, 3, 1)
        plt.imshow(rgb_uint8)  # 直接显示BGR格式
        plt.title("Original BGR Image")
        plt.axis('off')
        
        # 显示深度图像
        plt.subplot(1, 3, 2)
        depth_normalized = cv2.normalize(self.depth, None, 0, 255, cv2.NORM_MINMAX)
        plt.imshow(depth_normalized, cmap='jet')
        plt.title("Depth Map")
        plt.axis('off')
        
        # 显示分割结果
        plt.subplot(1, 3, 3)
        plt.imshow(self.seg, cmap='nipy_spectral')
        
        # 在每个掩码中心添加ID标签
        for mask in self.mask_info:
            # 计算掩码的中心坐标
            mask_area = (self.seg == mask['id'])
            y_indices, x_indices = np.where(mask_area)
            if len(y_indices) > 0 and len(x_indices) > 0:
                center_x = int(np.mean(x_indices))
                center_y = int(np.mean(y_indices))
                
                # 添加文本标签
                plt.text(center_x, center_y, str(mask['id']), 
                        fontsize=8, weight='bold',
                        ha='center', va='center',
                        color='white', bbox=dict(facecolor='black', alpha=0.7, boxstyle='round'))
        
        plt.title(f"Segmentation (Found {len(self.mask_info)} objects)")
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()

def process_npy_file(input_path, model_type="vit_h", visualize=True):
    """
    处理NPY文件的完整流程
    :param input_path: 输入NPY文件路径
    :param model_type: SAM模型类型(vit_b/vit_l/vit_h)
    :param visualize: 是否显示可视化结果
    """
    # 初始化分割器
    segmenter = NPYSegmenter(model_type=model_type)
    
    # 加载数据
    segmenter.load_npy_data(input_path)
    
    # 生成分割
    seg = segmenter.generate_segmentation()
    
    # 保存结果
    output_path = segmenter.save_results()
    
    # 可视化
    if visualize:
        segmenter.visualize()
    
    return output_path

# 使用示例
if __name__ == "__main__":
    # 替换为你的.npy文件路径
    npy_file = "./frame_20250512_164154_571.npy"
    
    # 处理文件
    process_npy_file(
        input_path=npy_file,
        model_type="vit_h",  # 可选: "vit_l" 或 "vit_h" 更大的模型
        visualize=True
    )