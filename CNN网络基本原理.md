# CNN（卷积神经网络）基本原理与常用公式

## 1. 基本原理

### 1.1 直觉：从“局部”到“全局”

CNN 是受生物视觉皮层启发的**前馈神经网络**，核心思想可概括为三点：

1. **局部感受野（Local Receptive Field）**：每个神经元只连接输入的一小块局部区域，而不是像全连接层那样连接全部像素。图像中相邻像素高度相关，局部特征（边缘、角点、纹理）足以作为高层语义的构建块。
2. **权重共享（Weight Sharing）**：同一个卷积核在整张特征图上滑动，使用同一组参数提取同类特征。这带来**平移等变性**（输入平移，输出特征也随之平移），并大幅减少参数量。
3. **层级抽象（Hierarchical Feature Learning）**：浅层卷积提取边缘、颜色、纹理等低级特征；中层组合成形状、部件；深层形成物体级语义表示。端到端训练自动学习这些层级特征，无需人工设计特征。

### 1.2 与全连接网络（MLP）的对比

| 对比项 | 全连接网络 (MLP) | 卷积神经网络 (CNN) |
|---|---|---|
| 连接方式 | 每个神经元连接上一层全部节点 | 局部连接 + 权重共享 |
| 参数量 | 随输入尺寸平方级增长 | 与输入尺寸无关，仅取决于核大小和通道数 |
| 空间结构 | 需将图像展平，丢失邻域关系 | 保留二维/三维空间结构 |
| 平移特性 | 不具平移等变性 | 卷积天然具有平移等变性 |
| 归纳偏置 | 弱 | 局部性 + 平移不变性先验 |

### 1.3 典型整体结构

一个典型 CNN 由以下模块堆叠而成：

```
输入图像 → [卷积 → BN → 激活 → 池化] × N → 展平 / 全局池化 → 全连接 → 输出（Softmax/回归）
```

- **卷积层**：线性变换 + 局部连接 + 权重共享，负责特征提取；
- **归一化层**：稳定训练、加速收敛（如 BN、LN、GN）；
- **激活函数**：引入非线性，使多层堆叠具备强表达能力；
- **池化层 / 下采样**：降低分辨率、扩大感受野、增强一定程度的平移不变性；
- **全连接层 / 分类头**：把特征映射为类别得分或回归值；
- **残差/密集连接**：改善梯度流动，支撑深层网络训练。

### 1.4 前向与反向传播

- **前向传播（Forward）**：输入张量逐层经过上述算子，得到预测输出 $\hat{y}$，并计算损失 $\mathcal{L}(\hat{y}, y)$。
- **反向传播（Backward）**：依据链式法则从损失开始逐层回传梯度，利用卷积/池化等算子的导数更新权重。
- **参数更新**：优化器（SGD、Momentum、Adam 等）根据梯度更新权重，反复迭代直至收敛。

---

## 2. 数据表示与维度约定

CNN 处理的数据通常表示为张量：

- 输入：$(N, C_{in}, H, W)$，其中 $N$ 为批大小，$C$ 为通道数，$H,W$ 为高、宽；
- 卷积核权重：$(C_{out}, C_{in}/g, K_h, K_w)$，$g$ 为分组数；
- 输出特征图：$(N, C_{out}, H_{out}, W_{out})$；
- 全连接权重：$(C_{out}, C_{in})$，偏置：$(C_{out},)$。

说明：部分文献/框架使用 $(N, H, W, C)$ 的通道在后格式（NHWC），本文公式统一按 NCHW 约定书写。

---

## 3. 常用算子与数学公式

### 3.1 二维卷积（2D Convolution）

严格来说，深度学习框架中的“卷积”实现的是**互相关（cross-correlation）**，不翻转卷积核。单通道输入、单输出通道的卷积为：
> NOTE:卷积核一般为3x3的矩阵，把卷积核盖在输入矩阵上，从左上角开始进行向量乘法(卷积核与被它盖住的部分先展开为1x9的向量再相乘)计算，从左到右从上到下移动卷积核的位置，一次移动一行或一列，并将计算结果放入输出矩阵的对应位置。

$$
Y[i,j] = \sum_{u=0}^{K_h-1}\sum_{v=0}^{K_w-1} X[i\cdot S + u - P,\; j\cdot S + v - P]\cdot W[u,v] + b
$$

```python
#单次运算
    i0, j0 = 0, 3
    patch = X[i0:i0 + 3, j0:j0 + 3].reshape(-1)#行优先展开成一维行向量
    k_flat = K.reshape(-1)#行优先展开为一维行向量
    dot = float(np.dot(k_flat, patch))#向量乘法得到一个数
```

多通道一般形式（含空洞率 $d$、分组数 $g$）：
> NOTE:多通道即用不同的卷积核与同一个X矩阵卷积，结果放入不同的组内

$$
Y[o,i,j] = b[o] + \sum_{m=0}^{C_{in}/g-1}\sum_{u=0}^{K_h-1}\sum_{v=0}^{K_w-1}
X[g_o\cdot(C_{in}/g)+m,\; i\cdot S + d\cdot u - P,\; j\cdot S + d\cdot v - P]\cdot W[o,m,u,v]
$$

其中 $o$ 为输出通道索引，$g_o=\lfloor o/(C_{out}/g)\rfloor$ 表示所属分组。

**代码实现卷积**
```python
def im2col(X, k, stride=1, pad=0):
    """
    把输入 X 按 k×k 滑窗展开成列矩阵：
      X_col 形状为 (k*k, H_out*W_out)，每一列是一个展平的局部感受野。

    利用 NumPy 的 sliding_window_view 先得到所有滑窗，
    再通过 transpose + reshape 整理成 im2col 矩阵。
    """
    X = np.asarray(X, dtype=np.float64)
    if pad > 0:
        X = np.pad(X, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    #计算输出矩阵的尺寸，向下取整
    H, W = X.shape
    H_out = (H - k) // stride + 1
    W_out = (W - k) // stride + 1

    # 窗口视图形状: (Ho, Wo, k, k)（当 stride=1 时）
    windows = sliding_window_view(X, (k, k))[::stride, ::stride]
    # 转置为 (k, k, Ho, Wo)，再展平为 (k*k, Ho*Wo)
    X_col = windows.transpose(2, 3, 0, 1).reshape(k * k, H_out * W_out)
    return X_col, H_out, W_out


def conv2d_matmul(X, kernel, stride=1, pad=0):
    """
    卷积 = 矩阵乘法：Y = W_row · X_col
    W_row 为展平后的卷积核行向量，形状 (1, k*k)。
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    k = kernel.shape[0]
    X_col, H_out, W_out = im2col(X, k, stride, pad)

    W_row = kernel.reshape(1, k * k)                  # (1, kk)
    Y_vec = np.matmul(W_row, X_col)                   # (1, H_out*W_out)
    Y = Y_vec.reshape(H_out, W_out)
    return Y, X_col, H_out, W_out
```

**符号定义**：

- $K_h, K_w$：卷积核高、宽；$S$：步幅（stride）；$P$：填充（padding）；$d$：空洞率（dilation）；
- $C_{in}, C_{out}$：输入、输出通道数；$g$：分组数；$b$：偏置。

**输出尺寸**（高、宽同理）：

$$
H_{out} = \left\lfloor \frac{H_{in} + 2P - d\,(K_h-1) - 1}{S} \right\rfloor + 1
$$

常见的 **Same 填充**（令输出尺寸 $\lceil H_{in}/S\rceil$）取：

$$
P = \left\lfloor \frac{d\,(K_h-1)}{2} \right\rfloor \quad(\text{当 } S=1,\; K_h \text{ 为奇数时 } P=(K_h-1)/2)
$$

**参数量与计算量**（单层卷积）：

$$
\#\text{Params} = C_{out}\cdot\frac{C_{in}}{g}\cdot K_h\cdot K_w + C_{out}
$$

$$
\text{MACs} = H_{out}\cdot W_{out}\cdot C_{out}\cdot\frac{C_{in}}{g}\cdot K_h\cdot K_w
\qquad
\text{FLOPs} \approx 2\times \text{MACs}
$$

> 1 次 MAC（乘加）通常计为 2 次浮点运算（1 乘 + 1 加）。

**常见卷积变体**：

| 变体 | 核心思想 | 参数量（忽略偏置） |
|---|---|---|
| 标准卷积 | 每输出通道连接全部输入通道 | $C_{out} C_{in} K_h K_w$ |
| $1\times1$ 卷积 | 只在通道维混合，用于升降维 | $C_{out} C_{in}$ |
| 分组卷积（Group Conv） | 通道分组，各组独立卷积 | $C_{out}(C_{in}/g)K_hK_w$ |
| 深度卷积（Depthwise Conv） | 每组仅 1 个输入通道（$g=C_{in}$） | $C_{out}=C_{in}$ 时：$C_{in}K_hK_w$ |
| 深度可分离卷积（Depthwise Separable） | 深度卷积 + $1\times1$ 逐点卷积 | $C_{in}K_hK_w + C_{in}C_{out}$ |
| 空洞卷积（Dilated Conv） | 卷积核元素间插入空洞，扩大感受野 | 同标准卷积 |
| 转置卷积（Transposed Conv） | 上采样/反卷积，可学习 | $C_{in}C_{out}K_hK_w$ |
| 可变形卷积（Deformable Conv） | 采样位置可学习偏移 | 略 |

深度可分离卷积与标准卷积的参数量之比约为：

$$
\frac{C_{in}K_hK_w + C_{in}C_{out}}{C_{out}C_{in}K_hK_w} = \frac{1}{C_{out}} + \frac{1}{K_hK_w}
$$

### 3.2 激活函数（Activation Functions）

激活函数为网络引入非线性；若无激活函数，多层线性变换叠加仍等价于单层线性变换。

| 名称 | 公式 | 导数 |
|---|---|---|
| Sigmoid | $\sigma(x)=\dfrac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |
| Tanh | $\tanh(x)=\dfrac{e^x-e^{-x}}{e^x+e^{-x}}$ | $1-\tanh^2(x)$ |
| ReLU | $\max(0,x)$ | $\mathbb{1}_{x>0}$ |
| Leaky ReLU | $\max(\alpha x, x)$，$\alpha$ 小正数（如 0.01） | $1\ (x>0)$，$\alpha\ (x\le 0)$ |
| PReLU | $\max(\alpha x, x)$，$\alpha$ 可学习 | 同上，$\alpha$ 参与学习 |
| ELU | $x\ (x>0)$；$\alpha(e^x-1)\ (x\le0)$ | $1\ (x>0)$；$\alpha e^x\ (x\le0)$ |
| GELU | $x\,\Phi(x)\approx 0.5x\left(1+\tanh\left(\sqrt{2/\pi}\,(x+0.044715x^3)\right)\right)$ | 近似 $ \Phi(x)+x\phi(x)$ |
| SiLU / Swish | $x\cdot\sigma(x)$ | $\sigma(x)+x\sigma(x)(1-\sigma(x))$ |
| Softmax | $p_i=\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | $\dfrac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)$ |

其中 $\Phi(\cdot)$ 为标准正态分布累积分布函数，$\phi(\cdot)$ 为其概率密度函数。

**Softmax 数值稳定性**：计算时通常减去最大值，$p_i=\dfrac{e^{z_i-\max_j z_j}}{\sum_k e^{z_k-\max_j z_j}}$，结果不变且避免指数溢出。

### 3.3 池化（Pooling）

池化对局部区域做下采样，不引入可学习参数：

- **最大池化（Max Pooling）**：

$$
Y[i,j] = \max_{0\le u<K_h,\;0\le v<K_w} X[i\cdot S+u,\; j\cdot S+v]
$$

- **平均池化（Average Pooling）**：

$$
Y[i,j] = \frac{1}{K_hK_w}\sum_{u=0}^{K_h-1}\sum_{v=0}^{K_w-1} X[i\cdot S+u,\; j\cdot S+v]
$$

- **全局平均池化（Global Average Pooling, GAP）**：在每个通道上对整张特征图取平均，

$$
y_c = \frac{1}{H W}\sum_{i=0}^{H-1}\sum_{j=0}^{W-1} X[c,i,j]
$$

GAP 常用于替代大尺寸全连接层，大幅减少参数量并降低过拟合风险（如 ResNet、MobileNet 的分类头）。

输出尺寸公式与卷积相同（池化无膨胀系数，$d=1$）：

$$
H_{out} = \left\lfloor \frac{H_{in}+2P-K_h}{S} \right\rfloor + 1
$$

反向传播时：最大池化把梯度传给局部最大值所在位置（其余为 0）；平均池化把梯度平均分配到窗口内每个位置。

### 3.4 全连接层（Fully Connected, FC）

$$
y = W x + b,\qquad y_i = \sum_{j} W_{ij}x_j + b_i
$$

参数量 $= C_{in}C_{out}+C_{out}$，MACs $= C_{in}C_{out}$。若输入为特征图，通常先展平（Flatten）为一维向量。

### 3.5 归一化层（Batch Normalization 等）

**批归一化（Batch Normalization, BN）**：对一个 mini-batch 内同一通道的所有样本和空间位置做标准化，再仿射变换：

$$
\mu_B = \frac{1}{N H W}\sum_{n=1}^{N}\sum_{i=1}^{H}\sum_{j=1}^{W} x_{n,c,i,j},
\qquad
\sigma_B^2 = \frac{1}{N H W}\sum_{n=1}^{N}\sum_{i=1}^{H}\sum_{j=1}^{W} (x_{n,c,i,j}-\mu_B)^2
$$

$$
\hat{x} = \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad
y = \gamma\,\hat{x} + \beta
$$

其中 $\gamma,\beta$ 为可学习的缩放与偏移参数，$\epsilon$ 为防止除零的小常数。

- **训练时**：使用当前 mini-batch 的均值/方差，同时用滑动平均维护全局统计量：

$$
\hat{\mu} \leftarrow (1-m)\hat{\mu} + m\,\mu_B,\qquad
\hat{\sigma}^2 \leftarrow (1-m)\hat{\sigma}^2 + m\,\sigma_B^2
$$

- **推理时**：使用滑动平均得到的 $\hat{\mu},\hat{\sigma}^2$，因此 BN 可折叠进前一层卷积或后一层线性变换。

**BN 融合（推理阶段）**：卷积后接 BN 时，

$$
y = \gamma\frac{W*x+b-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
= W'*x + b'
$$

其中

$$
W' = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W,\qquad
b' = \frac{\gamma\,(b-\mu)}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

硬件部署时融合 BN 可消除额外归一化开销，且几乎无损精度。

**其他归一化**（区别在于统计量沿哪些维度计算）：

| 方法 | 统计维度 | 适用场景 |
|---|---|---|
| Batch Norm (BN) | $(N,H,W)$，逐通道 | 大 batch 的 CNN 分类 |
| Layer Norm (LN) | $(C,H,W)$，逐样本 | Transformer、RNN、小 batch |
| Instance Norm (IN) | $(H,W)$，逐样本逐通道 | 风格迁移、图像生成 |
| Group Norm (GN) | 通道分组后 $(C/g,H,W)$，逐样本逐组 | 小 batch 检测/分割 |

### 3.6 Dropout

训练时以概率 $p$ 随机将神经元输出置零，并以 $1/(1-p)$ 缩放保留的激活（Inverted Dropout）：

$$
m_j \sim \mathrm{Bernoulli}(1-p),\qquad
\tilde{h}_j = \frac{m_j}{1-p}h_j
$$

推理时关闭 Dropout（等价于使用全部神经元并按期望缩放），可视为一种模型集成与正则化手段。

### 3.7 残差连接与跳跃连接

**残差块（ResNet）**：

$$
y = F(x;\{W_i\}) + x
$$

当输入输出维度不一致时用 $1\times1$ 卷积投影：$y=F(x)+W_s x$。其优点在于反向传播中梯度包含恒等路径：

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}\left(1+\frac{\partial F}{\partial x}\right)
$$

可缓解深层网络的梯度消失问题。

**密集连接（DenseNet）**：第 $l$ 层输入为前面所有层特征的拼接：$x_l = H_l([x_0,x_1,\dots,x_{l-1}])$。

### 3.8 损失函数（Loss Functions）

- **均方误差（MSE）**（回归任务）：

$$
\mathcal{L}_{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
$$

- **交叉熵损失（Cross-Entropy）**（分类任务，配合 Softmax）：

$$
\mathcal{L}_{CE} = -\frac{1}{N}\sum_{n=1}^{N}\sum_{c=1}^{C} y_{n,c}\log p_{n,c},
\qquad p_{n,c}=\frac{e^{z_{n,c}}}{\sum_k e^{z_{n,k}}}
$$

单标签独热编码时化为 $\mathcal{L}_{CE}=-\frac{1}{N}\sum_n \log p_{n,y_n}$。其对 logits 的梯度形式非常简洁：

$$
\frac{\partial \mathcal{L}_{CE}}{\partial z_{n,c}} = \frac{1}{N}(p_{n,c}-y_{n,c})
$$

- **二元交叉熵（BCE）**（多标签/二分类）：

$$
\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{n=1}^{N}\left[y_n\log \sigma(z_n) + (1-y_n)\log(1-\sigma(z_n))\right]
$$

- **Focal Loss**（缓解类别不平衡，$\gamma\ge 0$）：

$$
\mathcal{L}_{focal} = -\frac{1}{N}\sum_n \alpha\,(1-p_{n,y_n})^\gamma \log p_{n,y_n}
$$

- **L1 / L2 正则项**：

$$
\mathcal{L}_{L1} = \lambda\sum_\theta |\theta|,\qquad
\mathcal{L}_{L2} = \frac{\lambda}{2}\sum_\theta \theta^2
$$

其中 $L2$ 正则等价于权重衰减（weight decay）。

### 3.9 反向传播中的梯度公式

设卷积输出 $Y = X * W$，上游梯度 $G=\partial \mathcal{L}/\partial Y$，则（按互相关约定）：

- **对权重的梯度**：

$$
\frac{\partial \mathcal{L}}{\partial W[u,v]} = \sum_{i,j} G[i,j]\cdot X[iS+u-P,\;jS+v-P]
$$

（完整多通道形式为输入与上游梯度的互相关。）

- **对输入的梯度**：将上游梯度做**全卷积**（等价于对翻转后的卷积核做转置卷积），把每个输出位置的梯度按权重散射回对应输入位置。

对于全连接层 $y=Wx$：

$$
\frac{\partial \mathcal{L}}{\partial W} = G x^{\top},\qquad
\frac{\partial \mathcal{L}}{\partial x} = W^{\top}G
$$

对于最大池化的反向传播，梯度仅流向窗口内最大值所在位置；若存在多个相同最大值，通常约定传给其中一个。

### 3.10 优化器相关公式

记 $\theta_t$ 为第 $t$ 步参数，$g_t=\nabla_\theta \mathcal{L}(\theta_{t-1})$，$\eta$ 为学习率：

- **SGD**：

$$
\theta_t = \theta_{t-1} - \eta\,g_t
$$

- **SGD with Momentum**（动量系数 $\beta$）：

$$
v_t = \beta v_{t-1} + g_t,\qquad \theta_t = \theta_{t-1} - \eta\,v_t
$$

- **Adam**：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t},\qquad
\hat{v}_t = \frac{v_t}{1-\beta_2^t},\qquad
\theta_t = \theta_{t-1} - \eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

（$\beta_1$ 默认 0.9，$\beta_2$ 默认 0.999，$\epsilon$ 默认 $10^{-8}$。）

### 3.11 感受野（Receptive Field）计算

感受野指输出特征图上一个单元对应的输入图像区域大小。逐层递推：

$$
r_l = r_{l-1} + (K_l - 1)\cdot j_{l-1},\qquad
j_l = j_{l-1}\cdot S_l
$$

初值 $r_0=1,\; j_0=1$。其中 $r_l$ 为第 $l$ 层感受野，$j_l$ 为该层特征图上相邻单元在输入图像上的间距（累计步幅）。例如两个 $3\times3$、$S=1$ 的卷积堆叠，感受野为 $1+(3-1)+(3-1)=5$。

### 3.12 参数量与计算量统计

- 卷积层：$\text{Params}=C_{out}\frac{C_{in}}{g}K_hK_w+C_{out}$；
- 全连接层：$\text{Params}=C_{in}C_{out}+C_{out}$；
- BN 层：$\text{Params}=2C$（$\gamma,\beta$）；
- 卷积层 MACs：$H_{out}W_{out}C_{out}\frac{C_{in}}{g}K_hK_w$；
- 全连接层 MACs：$C_{in}C_{out}$。

计算量的单位换算：$1\ \text{GMACs}=10^9$ 次乘加 $\approx 2\times10^9\ \text{FLOPs}$（若计入加法和乘法的区别需按具体算子统计）。

---

## 4. 常见术语及定义

### 4.1 结构与数据

| 术语 | 英文 | 定义 |
|---|---|---|
| 卷积核 / 滤波器 | Kernel / Filter | 可学习的小尺寸权重矩阵，在输入上滑动提取特征；一个输出通道对应一组卷积核 |
| 特征图 | Feature Map | 卷积/池化层输出的二维或三维响应图，表示某种特征的激活强度分布 |
| 通道 | Channel | 特征图或图像的深度维度；RGB 图像有 3 个通道，卷积层可输出任意通道数 |
| 感受野 | Receptive Field | 输出特征图上一个位置所对应的输入区域大小 |
| 步幅 | Stride | 卷积核每次滑动的步长，步幅越大输出分辨率越低 |
| 填充 | Padding | 在输入边界补零（或其他值），用于控制输出尺寸和保留边缘信息 |
| 空洞率 | Dilation | 卷积核元素之间插入的空隙间隔，用于在不增加参数的情况下扩大感受野 |
| 分组 | Groups | 将输入/输出通道分组，各组独立卷积，降低参数量和计算量 |
| 偏置 | Bias | 卷积/线性层中加到输出上的可学习标量，每个输出通道一个 |
| 线性层 / 全连接层 | Linear / FC | 每个输出单元与全部输入单元相连的仿射变换 |
| 展平 | Flatten | 将多维特征图拉平成一维向量，便于接入全连接层 |
| 分类头 | Head | 接在主干网络之后、输出最终预测结果的部分（FC、GAP + FC 等） |
| 主干网络 | Backbone | 负责特征提取的主体网络部分 |
| 跳跃连接 | Skip / Residual Connection | 将某层输入直接加到或拼接到后面层输出，改善梯度传播 |
| 瓶颈结构 | Bottleneck | 用 $1\times1$ 卷积先降维、再变换、再升维的结构，减少计算量 |

### 4.2 训练与优化

| 术语 | 英文 | 定义 |
|---|---|---|
| 参数 | Parameter | 网络通过训练学习得到的量，如卷积核权重、偏置、BN 的 $\gamma,\beta$ |
| 超参数 | Hyperparameter | 训练前人为设定、不通过梯度学习的量，如学习率、batch size、卷积核大小、层数 |
| 批次 | Batch / Mini-batch | 一次前向/反向传播同时处理的一组样本 |
| 迭代 | Iteration / Step | 一次参数更新，通常对应处理一个 mini-batch |
| 轮次 | Epoch | 完整遍历一遍训练集 |
| 学习率 | Learning Rate | 控制参数更新步长的超参数 |
| 前向传播 | Forward Propagation | 输入经网络逐层计算得到预测输出的过程 |
| 反向传播 | Backward Propagation | 利用链式法则从损失回传梯度并更新参数的过程 |
| 梯度消失 / 爆炸 | Vanishing / Exploding Gradient | 深层网络反传时梯度逐层趋近于 0 或发散，导致训练困难 |
| 过拟合 | Overfitting | 模型在训练集表现好、在未见数据上泛化差 |
| 欠拟合 | Underfitting | 模型容量或训练不足，训练集和测试集表现都差 |
| 正则化 | Regularization | 抑制过拟合的手段，如权重衰减、Dropout、数据增强、早停 |
| 数据增强 | Data Augmentation | 对训练样本做翻转、裁剪、颜色扰动等变换，扩充数据多样性 |
| 迁移学习 / 微调 | Transfer Learning / Fine-tuning | 复用预训练模型权重，在新任务上继续训练或调整部分层 |
| 批归一化 | Batch Normalization | 对 mini-batch 激活做标准化再仿射变换，加速收敛并稳定训练 |
| 早停 | Early Stopping | 验证集指标不再提升时提前终止训练，防止过拟合 |

### 4.3 评价指标

| 术语 | 定义 / 公式 |
|---|---|
| 准确率（Accuracy） | $\dfrac{TP+TN}{TP+TN+FP+FN}$ |
| 精确率（Precision） | $\dfrac{TP}{TP+FP}$ |
| 召回率（Recall） | $\dfrac{TP}{TP+FN}$ |
| F1 分数 | $F_1 = \dfrac{2\cdot Precision\cdot Recall}{Precision+Recall}$ |
| 混淆矩阵 | 行/列分别为真实类别与预测类别的计数矩阵 |
| 交并比（IoU） | $IoU=\dfrac{|A\cap B|}{|A\cup B|}$，常用于目标检测/分割 |
| mAP | 各类别 AP（PR 曲线下面积）的平均值，常用于目标检测 |

### 4.4 硬件实现与模型压缩相关

| 术语 | 定义 |
|---|---|
| MAC | Multiply-Accumulate，乘加运算，$a\leftarrow a+b\times c$，硬件加速器的核心运算单元 |
| 参数量 / 模型大小 | 网络参数总个数；按位宽换算存储开销，如 FP32 每参数 4 字节 |
| FLOPs | 浮点运算次数，衡量模型计算复杂度 |
| 稀疏度 | 权重或激活中零元素所占比例；剪枝后可利用稀疏性跳过无效计算 |
| 量化 | 将浮点权重/激活映射为低位宽整数或定点数的过程 |
| PTQ / QAT | 训练后量化（Post-Training Quantization）/ 量化感知训练（Quantization-Aware Training） |
| 对称/非对称量化 | 量化零点 $z=0$ 为对称量化；$z\ne 0$ 为非对称量化 |
| 量化公式 | $q=\mathrm{clamp}\left(\mathrm{round}\left(\dfrac{x}{s}\right)+z,\;q_{\min},q_{\max}\right)$，反量化 $\hat{x}=s(q-z)$ |
| 剪枝 | 移除不重要的权重、通道或层，得到稀疏/紧凑模型 |
| 知识蒸馏 | 用大模型（教师）的软标签指导小模型（学生）训练 |
| 低秩分解 | 将权重矩阵分解为多个小矩阵乘积（如 SVD），减少参数与计算 |
| im2col | 将卷积滑窗展开成矩阵列，转换为 GEMM 矩阵乘实现 |
| Winograd 卷积 | 通过变换域快速卷积算法减少乘法次数（如 $F(2\times2,3\times3)$） |
| FFT 卷积 | 利用快速傅里叶变换在频域计算大核卷积 |
| BN 融合 | 推理时将 BN 参数吸收进相邻卷积/线性层权重与偏置 |
| 数据流 | 硬件加速器中计算与存储的调度方式，如权重固定、输出固定、行固定等 |
| 片上缓存 | FPGA/ASIC 上用于暂存输入、权重、部分和的片上存储（BRAM/寄存器等） |
| Roofline 模型 | 以计算强度（FLOPs/Byte）分析性能受算力还是访存带宽限制的模型 |

---

## 5. 经典 CNN 结构演进（简表）

| 网络 | 年份 | 关键贡献 |
|---|---|---|
| LeNet-5 | 1998 | 卷积 + 池化 + 全连接的手写数字识别经典结构 |
| AlexNet | 2012 | ReLU、Dropout、数据增强、GPU 训练，ImageNet 突破 |
| VGG | 2014 | 用连续 $3\times3$ 小卷积堆叠替代大卷积核，结构规整 |
| GoogLeNet / Inception | 2014 | Inception 多分支结构、$1\times1$ 卷积降维、全局平均池化 |
| ResNet | 2015 | 残差连接，训练超过百层的深度网络 |
| DenseNet | 2017 | 密集连接，特征复用 |
| MobileNet 系列 | 2017– | 深度可分离卷积、倒残差、SE 注意力，面向移动端 |
| EfficientNet | 2019 | 复合缩放（深度/宽度/分辨率） |
| ConvNeXt | 2022 | 借鉴 Transformer 设计现代化的纯卷积网络 |

**一个小示例：LeNet-5 的特征尺寸变化**

输入 $32\times32\times1$ → 卷积 $5\times5$（6 通道，$S=1$）→ $28\times28\times6$ → 池化 $2\times2$（$S=2$）→ $14\times14\times6$ → 卷积 $5\times5$（16 通道）→ $10\times10\times16$ → 池化 $2\times2$ → $5\times5\times16$ → 展平为 400 维 → 全连接 120 → 全连接 84 → 输出 10。

---

## 6. 小结

- CNN 以**局部连接、权重共享、层级抽象**为核心，特别适合处理图像等具有局部相关性和平移结构的数据；
- 卷积、激活、池化、归一化、全连接是基本算子，其数学形式与参数量/计算量公式是理解模型效率的基础；
- 感受野、参数量、MACs/FLOPs、量化与压缩等概念，是进一步学习 CNN 硬件加速器（FPGA/ASIC）设计时的重要基础。
