





# Semantic Segmentation for Robotic Grasping

to be added



### Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes
Martin Sundermeyer, Arsalan Mousavian, Rudolph Triebel, Dieter Fox
ICRA 2021


<p align="center">
  <img src="examples/clutter.jpg" width="640" title="Semantic Segmentation for Robotic Grasping"/>
</p>

## Installation


[segment anything](https://segment-anything.com/)

[code](https://github.com/facebookresearch/segment-anything)


## 深度图（Depth Map）转点云（Point Cloud）技术详解

## 1. 输入数据
### 深度图（Depth Map）
- **尺寸**：H × W 的二维矩阵
- **数值含义**：每个像素值代表该点到相机的垂直距离（Z轴）
- **无效值处理**：深度≤0表示无效点（如遮挡或噪声）

### 相机内参矩阵（K）
$$
K = \begin{bmatrix} 
f_x & 0 & c_x \\ 
0 & f_y & c_y \\ 
0 & 0 & 1 
\end{bmatrix}
$$
- $f_x, f_y$：x/y方向的焦距（像素单位）
- $c_x, c_y$：主点坐标（图像坐标系原点）


## 3. 数学原理证明

### 3.1 相机投影模型
根据小孔相机模型，3D点 $P_w(X,Y,Z)$ 到像素坐标 $(u,v)$ 的投影方程为：

$$
\begin{cases} 
u = f_x \cdot \dfrac{X}{Z} + c_x \\ 
v = f_y \cdot \dfrac{Y}{Z} + c_y 
\end{cases} \quad \text{(1)}
$$

其中：
- $(X,Y,Z)$：相机坐标系下的3D点坐标
- $(u,v)$：图像像素坐标
- $f_x, f_y$：x/y方向焦距
- $c_x, c_y$：主点偏移

### 3.2 反向投影推导
从像素坐标反推3D坐标的过程如下：

#### 步骤1：解投影方程
对公式(1)进行变形：

$$
\begin{cases} 
\dfrac{X}{Z} = \dfrac{u - c_x}{f_x} \\ 
\dfrac{Y}{Z} = \dfrac{v - c_y}{f_y} 
\end{cases} \quad \text{(2)}
$$

#### 步骤2：引入深度信息
已知深度值 $Z = \text{depth}(x,y)$，可得：

$$
\begin{cases} 
X = \dfrac{x - c_x}{f_x} \cdot Z \\ 
Y = \dfrac{y - c_y}{f_y} \cdot Z \\ 
Z = Z 
\end{cases} \quad \text{(3)}
$$

#### 步骤3：矩阵形式表示
将方程(3)表示为矩阵运算：

$$
\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = 
\begin{bmatrix} 
\dfrac{Z}{f_x} & 0 & -\dfrac{Z \cdot c_x}{f_x} \\ 
0 & \dfrac{Z}{f_y} & -\dfrac{Z \cdot c_y}{f_y} \\ 
0 & 0 & 1 
\end{bmatrix} 
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
$$

### 3.3 几何解释
```mermaid
graph TB
    A[像素坐标 (u,v)] --> B[减去主点 (c_x,c_y)]
    B --> C[除以焦距 (f_x,f_y)]
    C --> D[归一化坐标 (x',y')]
    D --> E[乘以深度 Z]
    E --> F[3D坐标 (X,Y,Z)]
```