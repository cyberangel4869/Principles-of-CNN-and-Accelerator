# 基于 FPGA 的比特级权重稀疏与混合比特神经网络加速器

**原文标题：** An FPGA-based bit-level weight sparsity and mixed-bit accelerator for neural networks

**作者：** Xianghong Hu<sup>a</sup>, Shansen Fu<sup>a,1</sup>, Yuanmiao Lin<sup>a</sup>, Xueming Li<sup>a</sup>, Chaoming Yang<sup>a</sup>, Rongfeng Li<sup>a</sup>, Hongmin Huang<sup>a,b</sup>, Shuting Cai<sup>a,*</sup>, Xiaoming Xiong<sup>a,*</sup>

**单位：**

- <sup>a</sup> 广东工业大学 集成电路学院与自动化学院，广州 510006，中国
- <sup>b</sup> 广东技术师范大学 电子与信息学院，广州 510665，中国

<sup>1</sup> Shansen Fu 对本文贡献相同，应视为共同第一作者。

\* 通信作者。E-mail: xianghonghu@gdut.edu.cn (X. Hu), 2112204243@mail2.gdut.edu.cn (S. Fu), 2112204073@mail2.gdut.edu.cn (Y. Lin), 2112004036@mail2.gdut.edu.cn (X. Li), 2112204108@mail2.gdut.edu.cn (C. Yang), 2112202086@mail2.gdut.edu.cn (R. Li), hhmin@gpnu.edu.cn (H. Huang), shutingcai@gdut.edu.cn (S. Cai), xmxiong@gdut.edu.cn (X. Xiong)。

**期刊：** Journal of Systems Architecture 166 (2025) 103463

**DOI：** https://doi.org/10.1016/j.sysarc.2025.103463

**收稿日期：** 2024 年 12 月 30 日；**修回日期：** 2025 年 5 月 13 日；**录用日期：** 2025 年 5 月 14 日；**在线发表：** 2025 年 5 月 28 日

> **基金资助：** 本工作部分得到广州市科技计划项目（2023B01J0007）、国家自然科学基金（62301165）、广东省基础与应用基础研究基金（2022A1515110774）资助。

---

## 摘要

比特级权重稀疏和混合比特量化被认为是提高卷积神经网络（CNN）加速器计算效率的有效方法。然而，不规则稀疏矩阵会大幅增加索引开销和硬件资源消耗。此外，加速器通常采用比特串行计算（BSC）来实现比特级权重稀疏，而传统 BSC 会导致 FPGA 平台上 DSP 与 LUT 资源利用不均衡，从而限制加速器整体性能的提升。

因此，本文提出了一种面向比特级权重稀疏与混合比特量化的加速器。我们首先提出一种非线性量化算法——比特级稀疏学习量化器（BSLQ），该算法能够在混合量化过程中保持高精度，并引导加速器利用 DSP 完成比特级权重稀疏计算。基于该算法，我们实现了多通道比特级稀疏（MCBS）方法，以缓解不规则性并减少与比特级稀疏相关的索引数量。最后，我们提出稀疏权重任意基暂存器（SWAB SPad）方法，无需读取激活值即可检索压缩权重，可节省 30.52% 的 LUT 和 64.02% 的 FF。实验结果表明，当使用 4/8 比特量化 ResNet50 和 VGG16 时，我们的方法精度与 32 位相当甚至更优（两个模型分别为 75.98% 和 73.70%）。与最先进的 FPGA 加速器相比，该加速器最高实现 5.36 倍的 DSP 效率提升和 8.87 倍的能效提升。

**关键词：** 卷积神经网络；硬件加速器；混合比特量化；比特级权重稀疏

---

## 1 引言

随着人工智能技术的快速发展，高精度卷积神经网络（CNN）在计算机视觉领域取得了显著成功 [1–3]。然而，这种成功伴随着 CNN 模型规模的显著增长，给其在深度学习加速器上的部署带来了巨大挑战。特别是在硬件资源和成本约束显著的嵌入式边缘设备中，只有通过压缩 CNN 模型的规模，才能提升加速器效率以满足高性能需求。目前，在算法层面，可以使用量化 [4–7] 和剪枝 [8,9] 等技术来减小神经网络模型的规模。其中，量化是更流行的方法之一。如图 1 所示，它通过将 32 位浮点数转换为定点数来压缩 CNN 模型参数，从而降低操作数位宽。这不仅减少了 DSP、LUT 等硬件资源的使用，而且在适当的量化算法与混合比特方法结合时，能够同时保持性能和精度。然而，这给硬件加速器设计带来了挑战，因为大多数支持混合比特计算的神经网络加速器 [10–12] 由于不同位宽计算需要重新配置数据流和乘累加（MAC）单元而变得复杂。此外，基于 DSP 的 MAC 单元通常只支持单一类型的乘法，导致 DSP 资源利用率不足，并对加速器整体性能产生负面影响。因此，设计支持多种位宽的混合比特加速器非常重要。

![图1 基于 DSP 的传统值稀疏与基于 LUT 的比特级稀疏](fig1.png)

**图 1.** 基于 DSP 的传统值稀疏与基于 LUT 的比特级稀疏。

此外，可以利用量化 CNN 模型 [13–16] 的稀疏性来实现进一步压缩。然而，在没有稀疏增强损失函数的情况下，网络权重的稀疏性非常有限。一些关注值稀疏的研究 [17,18] 采用剪枝来增加稀疏性，但这种方法存在固有局限。无论采用何种剪枝方法，要实现高稀疏率通常都需要花费大量时间进行微调和重训练，以在模型大小和精度之间取得最佳平衡 [19,20]。比特级稀疏为这些挑战提供了有效解决方案。具体而言，在 8 位定点量化权重中，每一位都是二进制的（0 或 1），因此在不损失精度的情况下，比特级天然具有 50% 的稀疏性。与消除零值计算的值稀疏相比，比特级稀疏能够有选择地跳过数据中的零比特。这种方法有助于在 CNN 加速器中同时实现高精度和高性能。

目前，实现具有比特级稀疏和混合比特的 CNN 加速器仍存在一些挑战。一方面，实现比特级稀疏的常用方法是比特串行 [21]。然而，当使用传统量化算法获得的权重执行 BSC [22] 时，MAC 中的乘法被移位操作取代，导致 DSP 空闲。只有在采用基于值的稀疏计算时，DSP 才被用于乘法，如图 1 所示。因此，当使用 BSC 实现比特级稀疏计算时，MAC 无法使用 DSP，只能使用 LUT。受限于 FPGA 平台上可用 LUT 的数量 [23]，吞吐率受到极大限制。同时利用 DSP 和 LUT 资源对于实现最佳性能至关重要。

![图2 基于比特串行计算的比特级稀疏](fig2.png)

**图 2.** 基于比特串行计算的比特级稀疏。

LQ-Nets 算法为比特串行计算提供了新思路，它用由 −1 和 1 组成的二进制编码向量以及一组任意基的定点数来表示量化权重，从而利用 DSP 的乘法替代传统比特串行中的移位操作。然而，LQ-Nets 算法有一个明显缺陷，即量化权重的二进制编码向量中没有 0 比特，因此缺乏比特级稀疏性，无法实现基于 DSP 的比特级稀疏 MAC 计算。另一方面，实现比特级稀疏会导致不规则稀疏矩阵 [24–26]，从而大大增加索引开销；而为获取压缩数据设计暂存器，如 SIMO SPad [27]，会消耗大量硬件资源。为解决上述问题，本文提出了一些解决方案。本文的主要贡献如下：

1. 提出了一种面向比特稀疏的非线性量化算法，称为比特级稀疏学习量化器（BSLQ）。该算法在 LQ-Net 的基础上进行改进，使量化后的权重不仅能够利用 DSP 实现比特级稀疏，而且能够保证网络精度不受影响。
2. 提出了一种高效的比特级稀疏方法，称为多通道比特级稀疏（MCBS）。它同时对多个通道的权重进行稀疏化，使它们共享一个公共索引，从而在 VGG16 上相比压缩稀疏滤波器（CSF）[27] 和传统比特级稀疏 [28] 分别将索引开销降低了 7.42 倍和 8.00 倍。
3. 提出了一种新颖的比特级稀疏权重简洁基暂存方法，称为稀疏权重任意基暂存器（SWAB SPad）。它从一组固定值中提取比特级稀疏权重的任意基，与 SIMO SPad 相比分别减少了 30.52% 的 LUT 和 64.02% 的 FF 使用量。
4. 基于所提出的量化算法和比特级稀疏方法，设计了一个支持混合比特计算和比特级稀疏的加速器。在 ResNet50 和 VGG16 上测试时，该加速器相比 8 位非稀疏基线分别实现了 2.56 倍和 2.37 倍的 DSP 效率。

## 2 背景

### 2.1 比特级稀疏

图 2 展示了利用 BSC 实现比特级稀疏的过程。在该方法中， $n$ 位量化权重数据被分成 $n$ 个切片，利用加法和移位操作代替乘法。然而，尽管该方法能够利用权重的比特级稀疏性来加速计算，但它消耗大量 LUT 资源，并产生许多冗余和无效的加法。文献 [29] 提出了一种融合卷积 BSC，消除了无效加法。然而，由于非零比特分布不规则，它仍然存在内存访问效率低的问题。另一项研究 [30] 采用基于列的方法处理多个权重的比特级稀疏性，降低了不规则性、减少了索引存储并提高了加速器性能。然而，由于它基于比特串行方法，权重必须被拆分为单独的比特，与激活值进行按位与操作，然后根据索引值进行移位。这一过程消耗大量 LUT 资源。本文提出 BSLQ，在保持高精度的同时实现权重的非线性量化。这使得利用 DSP 实现比特级稀疏成为可能，并允许采用多通道比特级稀疏（MCBS）方法，从而降低矩阵不规则性并最小化索引数量。

### 2.2 稀疏压缩方法

图 3(a) 展示了 Eyeriss v2 [31] 的压缩稀疏列（CSC）方法，它采用计数向量和地址向量构建索引。计数向量表示未压缩数据流中前一个非零值之前前导零的数量，而地址向量表示压缩权重矩阵每列中第一个非零值的位置，存储从 address[0] 到 address[12] 的 13 个地址。当访问第二列中的非零权重时，从地址向量中检索 address[1] 和 address[2]，它们提供非零权重地址的包含下界和不包含上界，分别为 2 和 5，从而能够检索第二列中的三个非零权重 $c$、 $d$ 和 $e$。图 3(b) 对 CSC 方法进行了优化，设计了一种基于单向量的压缩稀疏滤波器（CSF）[27] 方法，仅使用一个计数向量进一步降低了索引开销。图 3(c) 展示了传统的比特级稀疏压缩方法。基于值的稀疏和操作数稀疏都会产生显著的索引开销，抵消了稀疏性带来的大部分加速收益。本文提出多通道比特级稀疏（MCBS）压缩方法，其中来自多个通道的权重共享一个索引，从而显著降低索引开销。

![图3 稀疏压缩与数据获取方法](fig3.png)

**图 3.** (a) 压缩稀疏列（CSC）；(b) 压缩稀疏滤波器（CSF）；(c) 比特级稀疏；(d) 单输入多输出暂存器（SIMO SPad）。

### 2.3 稀疏数据获取方法

在权重稀疏的情况下，通常需要根据索引提取相应的激活值进行计算。图 3(d) 展示了用于获取激活值的单输入多输出暂存器（SIMO SPad）[27]。尽管 SIMO SPad 相比传统的单输入单输出（SISO）方法 [27] 降低了资源消耗，但这种激活提取器的设计相对复杂，并且需要多次内存访问。此外，其支持的数据稀疏度受限于 SIMO SPad 中寄存器的数量。为解决这些局限，本文提出一种基于稀疏权重任意基的方法，称为稀疏权重任意基暂存器（SWAB SPad）。SWAB SPad 仅需要对预定义的一组基值进行数据提取，从而进一步降低资源消耗。

## 3 方法

### 3.1 算法优化

所提出的权重量化算法 BSLQ 见算法 1，它是对 LQ-Nets 算法 [32] 的改进。BSLQ 的优势在于，它在量化到低精度时保留了 LQ-Nets 的高精度，同时赋予量化权重比特级稀疏性，并使加速器能够利用 DSP 执行比特级稀疏计算。

BSLQ 的关键在于最小化输入数据的量化误差：

$$
y^{\ast}(x) = \arg\min \int \mu(x)(y(x)-x)^2 dx \qquad\text{(1)}
$$

其中 $x$ 是原始权重数据， $\mu(x)$ 是概率密度函数。为此，我们希望找到最优任意基 $B=[b_0,\ldots,b_{n-1}]$ 和编码 $V=[v_0,\ldots,v_{n-1}]\in(0,1)$，以最小化量化误差：

$$
y = (-1)^s \sum_{i=0}^{n-1} v_i \times b_i \qquad\text{(2)}
$$

其中 $s\in(0,1)$ 表示权重的符号（0 为正，1 为负）， $n$ 为量化位宽， $b_i$ 是任意基 $B$ 的元素， $v_i$ 是向量 $V$ 的元素。在 LQ-Nets 中， $v_i\in(-1,1)$，因此向量 $V$ 无法在硬件加速器中实现比特级稀疏。在本文中，向量 $V$ 被改进为 $v_i\in(0,1)$，因此可以通过零跳过方法实现比特级稀疏。

BSLQ 算法首先定义固定的任意基 $B$ 和向量 $V$（由量化位宽确定），然后将 $BV^T$ 与 $x$ 进行比较，找到使量化误差最小的 $V$，并确定量化权重 $y$。最后更新 $B$ 以进行下一轮训练。具体流程如下：(步骤 1) 将原始权重 $x$ 和任意基 $B$ 分别转换为绝对值 $x_{\mathrm{ab}}$ 和 $B_{\mathrm{ab}}$；(步骤 2) 根据量化位宽获得二进制编码向量 V_set，并将 V_set 与 $B_{\mathrm{ab}}$ 相乘得到 Q_level；(步骤 3) 处理步骤 2 得到的向量 Q_level 以获得 Q_level_threshold，并将其与 $x_{\mathrm{ab}}$ 比较以确定量化权重 $W_Q$；(步骤 4) 根据步骤 3 得到的 $W_Q$ 选择 V_set 中对应的值作为 $V_Q$，然后更新 $B$。下面详细描述每个步骤。

**STEP1：** 在算法 1 的第 1 至 2 步中，我们首先获得 $x$ 和 $B$ 的绝对值（即 $x_{\mathrm{ab}}$ 和 $B_{\mathrm{ab}}$），然后将 $x$ 的符号位保存到 Signs_x，其中 Signs_x $= [s_0,\ldots,s_{N-1}] \in \lbrace0,1\rbrace^N$。

**STEP2：** 在第 3 至 10 步中，我们将从 $[0,0,\ldots,0]$ 到 $[1,1,\ldots,1]$ 的所有 $n$ 位二进制编码枚举为 V_set。因此，V_set 包含 $n$ 位量化下所有可能的向量 $V$，其中 V_set $= [V_0,\ldots,V_{2^n-1}]$。接下来，在第 11 步中利用 V_set 和 Basis_ab 得到 $2^n$ 个量化电平 Q_level，其中 Q_level $= [q_0,\ldots,q_{2^n-1}]$，表示为：

$$
q_l = B_{\mathrm{ab}} V_l^T, \quad l \in [0, 2^n-1] \qquad\text{(3)}
$$

式 (3) 表明，给定固定任意基的绝对值 $B_{\mathrm{ab}}$，可以计算不同向量 $V$ 对应的量化电平 $q_l$。接下来，我们将在量化区间 $l_0,\ldots,l_{2^n-1}$ 内搜索使与 $x_{\mathrm{ab}}$ 的误差最小的 $q_l$，并确定其对应的唯一向量 $V$。

**STEP3：** 为了最小化量化误差，在第 12 步中，通过 Q_level $= [q_0,\ldots,q_{2^n-1}]$ 得到 Q_threshold_value $= [tv_0,\ldots,tv_{2^n-2}]$，表示为：

$$
tv_j = \frac{q_j+q_{j+1}}{2}, \quad j \in [0, 2^n-2] \qquad\text{(4)}
$$

式 (4) 计算 Q_level 中两个相邻 $q$ 值（即 $q_j$ 和 $q_{j+1}$）的平均值，并将其保存到 Q_threshold_value。然后，在第 15 步中，将 $x_{\mathrm{ab}} = [x_{\mathrm{ab},0},\ldots,x_{\mathrm{ab},N-1}]$ 与 Q_threshold_value 的所有值进行比较，并结合 Signs_x $= [s_0,\ldots,s_{N-1}]$ 得到 $W_Q = [y_0,\ldots,y_{N-1}]$，表示为：

$$
t_{v_j}^{\ast} = \arg\min_j |x_{\mathrm{ab},k} - t_{v_j}|^2, \quad k \in [0,N-1]
$$

$$
y_k = \begin{cases}
(-1)^{s_k} q_j, & \text{if } x_{\mathrm{ab},k} < t_{v_j}^{\ast} \\
(-1)^{s_k} q_{j+1}, & \text{if } x_{\mathrm{ab},k} > t_{v_j}^{\ast},
\end{cases}
\quad s_k \in (0,1)
\qquad\text{(5)}
$$

在式 (5) 中，我们将原始权重 $x_{\mathrm{ab},k}$ 与 $t_{v_j}$ 进行比较，以确定最优量化权重 $y_k$，从而最小化量化误差。

**STEP4：** 根据上述步骤得到的 $W_Q$，在第 15 步中，我们选择 V_set 中与 $q_l$ 对应的 $V_l$，并保存到 $V_Q$ 中，其中 $V_Q = [V_0^{\ast},\ldots,V_{N-1}^{\ast}]$，表示为：

$$
V_k^{\ast} = \begin{cases}
V_j, & \text{if } y_k = (-1)^{s_k} q_j \\
V_{j+1}, & \text{if } y_k = (-1)^{s_k} q_{j+1}
\end{cases}
\qquad\text{(6)}
$$

因此 $V_Q \subseteq V_{\mathrm{set}}$。接下来，在第 17 步中，利用 $V_Q$ 和 $x_{\mathrm{ab}}$ 得到 new_basis（ $nbs$），表示为：

$$
nbs = (V_Q V_Q^T)^{-1} V_Q x_{\mathrm{ab}} \qquad\text{(7)}
$$

最后，在第 18 步中，根据 m_avg 和 new_basis 更新 $B$。随后进行持续迭代训练，以最小化 $W_Q$ 与 $x$ 之间的误差。

尽管 LQ-Nets 可以训练高精度的 CNN，但其 $V$ 由 −1 和 1 组成，没有支持比特级稀疏的稀疏空间。BSLQ 通过提取权重符号，将 $V$ 修改为由 0 和 1 组成。这不仅扩展了数据表示范围，使网络在低精度量化时能够获得更高精度，而且提供了较大的稀疏空间，从而高效支持硬件上的比特级稀疏。下一章将分析如何利用该向量实现比特级稀疏，在权重数据中平衡稀疏性与索引。该方法将提高加速器的运行速度。

> **算法 1：比特级稀疏学习量化器（Bit-level Sparsity Learned Quantizer）**
>
> **参数：** 任意基 $B=[b_0,b_1,\ldots,b_{n-1}]$， $n$ 为指定的量化位宽；滑动平均 m_avg
>
> **输入：** 原始权重数据 $x=[x_0,x_1,\ldots,x_{N-1}]$
>
> **输出：** 量化权重 $W_Q$； $W_Q$ 的二进制编码 $V_Q=[V_0^{\ast},V_1^{\ast},\ldots,V_{N-1}^{\ast}]$； $W_Q$ 的符号位 Signs_x
>
> **过程：**
>
> 1: 将 $x$ 和 $B$ 转换为绝对值： $x_{\mathrm{ab}}$, $B_{\mathrm{ab}}$
> 2: 获取 $x$ 的符号：Signs_x
> 3: **for** $i$ in $2^n$ **do**
> 4: &emsp; $val = i$
> 5: &emsp; **for** $j$ in $n$ **do**
> 6: &emsp;&emsp; $V[j] = val \bmod 2$
> 7: &emsp;&emsp; $val = val // 2$
> 8: &emsp; **end for**
> 9: &emsp; V_set = append($V$)
> 10: **end for**
> 11: 由 $B_{\mathrm{ab}}$ 和 V_set 根据式 (3) 计算 Q_level
> 12: 由 Q_level 根据式 (4) 计算 Q_threshold_value
> 13: **for** $i$ in $2^n$ **do**
> 14: &emsp; 比较 Q_threshold_value 与 $x$，根据式 (5) 选择最佳 Q_level 作为 $W_Q$
> 15: &emsp; 由 Q_level 和 V_set 根据式 (6) 得到 $V_Q$
> 16: **end for**
> 17: 由 $V_Q$ 和 $x_{\mathrm{ab}}$ 根据式 (7) 计算 new_basis
> 18: 根据 m_avg 和 new_basis 更新 $B$

### 3.2 基于多通道的比特级稀疏方法

基于 BSLQ 算法，本节根据向量乘法的思想 [33] 提出多通道比特级稀疏（MCBS）方法，如图 4 所示。MCBS 利用来自不同通道的多组量化权重实现比特级稀疏，无需通过剪枝进行网络稀疏增强，从而获得显著稀疏的权重数据。不同于跳过每个权重中所有零比特的传统比特级稀疏方法 [29]，MCBS 将属于相邻通道的多个权重的向量数据 $V$ 组合起来，并从低位到高位依次搜索全零列。通过在多个权重之间共享索引，索引数量大大减少，即使在极低位宽的情况下也能实现可观的稀疏率。

以图 4 所示的 8 通道为例，共找到四组全零列，因此稀疏率为 50%。被丢弃的列位于位置 1、3、6 和 8，因此需要生成相应的 $B$ 索引，其中被丢弃位置标记为 0，有效位置标记为 1。然后，MAC 单元可以利用这些 Valid B Indices 选择相应的有效 $B$ 参与计算。选择有效 $B$ 的具体方法将在下一章讨论。有效列位于位置 2、4、5 和 7，分别定义为 $V_{\mathrm{validCol0}}$、 $V_{\mathrm{validCol1}}$、 $V_{\mathrm{validCol2}}$ 和 $V_{\mathrm{validCol3}}$。每个 $V_{\mathrm{validCol}}$ 被送入 MAC 单元，与属于相邻输入通道的相应 8 个激活值分别进行按位与操作。然后，结果在每一级累加，并乘以所选的 $B$ 值，以进行进一步累加。

![图4 基于多通道的比特级稀疏](fig4.png)

**图 4.** 基于多通道的比特级稀疏。

MCBS 不仅实现了权重的比特级稀疏，消除了大量无效计算，而且大大减少了内存使用。这是因为 MCBS 采用基于多通道权重的比特级稀疏，索引在多个通道之间共享，从而显著减少了索引数量。以图 4 中的 8 通道权重稀疏为例，应用比特级稀疏后，8 个通道的权重只需要一个 Valid B Index，硬件即可提取计算这 8 个通道权重所需的有效 $B$。此外，索引的大小可以根据量化精度动态调整。当浮点权重量化为 8 位定点数时，索引长度为 8；量化为 4 位定点数时，索引长度仅为 4。因此，该方法特别适合混合位宽配置。

为了评估 MCBS 相对于 CSC [31]、CSF [27] 和传统比特级稀疏 [28] 等其他压缩方法的优势，我们采用基于真实稀疏率（RSR）[30] 的策略，在 VGG16 和 ResNet18 上的比较结果如图 5 所示。这里 MCBS-4C/8C/16C 表示 MCBS 的 4、8 和 16 通道稀疏方案。CSC 和 CSF 方法通过剪枝进行网络稀疏增强，稀疏率低，导致大量索引。比特级稀疏可以实现理想的稀疏率 [30]，但其显著的不规则性导致每个权重都需要一个索引来指导计算，使其无法实现显著的稀疏率，并大大增加了内存访问。通过比较 4、8 和 16 通道稀疏方案的 RSR 可以发现，虽然 4 通道方案能在一定程度上提高稀疏率，但其索引数量是 8 通道方案的两倍，是 16 通道方案的四倍。16 通道稀疏方案的索引数量最少，但其稀疏率也最低。这是因为随着通道数增加，一列中所有元素同时为零的情况逐渐减少。因此，综合考虑稀疏率和索引开销，我们选择 8 通道稀疏方案，该方案在没有稀疏增强损失函数的情况下实现了 20% 以上的稀疏率。

![图5 不同压缩方法下的真实稀疏率](fig5.png)

**图 5.** 压缩稀疏列（CSC）、压缩稀疏滤波器（CSF）、比特级稀疏（BLS）以及 MCBS 不同通道数下的真实稀疏率（RSR），RSR =（理想稀疏率）/（（索引数）/10^6）：(a) VGG16；(b) ResNet18。

在 MCBS-8C 的情况下，我们的 MAC 并行度为 8。计算一组 8 通道数据所需的周期数取决于权重的量化位宽，这会影响峰值性能。例如，当权重被量化为 4 位且没有稀疏性时，将有 4 个非零列 $V_{\mathrm{validCol}}$，需要 4 个周期进行计算，峰值性能为 358.4 GOPS，是 8 位情况下的两倍，如表 1 所示。因此，当 MCBS 与混合比特量化结合时，可以进一步提高硬件性能。

**表 1.** MCBS-8C 在不同模式下的峰值性能。

| 模式 (A/W) | 并行度 | 周期 | 峰值性能 (GOPS) |
| --- | ---: | ---: | ---: |
| INT8 × INT8 | 8 | 8 | 179.2 |
| INT8 × INT4 | 8 | 4 | 358.4 |
| INT8 × INT2 | 8 | 2 | 716.8 |
| INT8 × Any | 8 | Any | 1433.6/Any |

### 3.3 稀疏权重任意基暂存方法

为了降低复杂暂存器读取所需稀疏数据所带来的硬件资源消耗，提出了一种名为稀疏权重任意基暂存器（SWAB SPad）的方法。与需要根据非零权重捕获相应激活值的基于值的稀疏方法不同，MCBS 是一种基于多通道权重的比特级稀疏方法，它获取的是权重操作数的比特级稀疏性。因此，稀疏权重不需要获取特定的激活值进行计算，而只需根据索引从一组 $B$ 中选择有效的 $B$，并将其输入 MAC 单元进行乘累加计算。此外，一组 $B$ 由一个卷积核共享，大大减少了内存访问次数。与 SIMO SPad [27] 相比，它可以节省 30.52% 的 LUT 和 64.02% 的 FF 资源，如表 2 所示。

![图6 SWAB SPad 的 8 位示例](fig6.png)

**图 6.** SWAB SPad 的 8 位示例。

SWAB SPad 为 8 位提取所需 $B$ 的机制如图 6 所示。首先，从权重缓冲和数据传输模块获得 $B$ 和 Valid B Index。 $B$ 由 8 个值组成，Valid B Index 位宽为 8，指示应从 $B$ 中提取哪些数据。然后，根据 Valid B Index 中有效位的数量确定 Flag 的值，表示这 8 个相邻通道的激活计算需要提取的 $B$ 的总数。接下来，Flag Count 从 0 开始对 Flag 计数，表示当前需要提取哪个 $B$ 值。Count Valid Index Num 表示 Valid B Index 中某个有效位之前有效位的总数，确保在不同 Flag Count 状态下搜索有效位时，之前已选取的有效 $B$ 值不会被重复选中。Count Valid Index Num、Flag Count 和 Valid B Index 共同决定 $B$ 值的提取。

接下来，我们分析提取前两个 $B$ 值的详细过程。当 Flag Count 为 0 时，表示需要提取第一个 $B$ 值。此时，应从 Valid B Index 的最低位置开始搜索有效位。当搜索到最低有效位（LSB）且其 Count Valid Index Num 为 0 时，表示它之前没有其他有效位，因此该位置的 $b_1$ 是第一个要提取的 $B$ 值。捕获第一个 $B$ 值后，Flag Count 变为 1。此时，我们需要在 $b_1$– $b_7$ 范围内提取有效 $B$ 值，因此从 Valid B Index 的第二个位置（即 LSB 起）开始搜索有效位。当我们找到第一个有效位时，其 Count Valid Index Num 为 0，这意味着在 Flag Count 为 0 时已经提取了 $B$ 值 $b_1$，因此应跳过它。我们继续在 Valid B Index 中搜索下一个有效位，直到找到一个 Count Valid Index Num 为 1 的位置，表示该位置之前已经提取过一个 $B$ 值。然后，我们将该位置的 $b_3$ 作为第二个 $B$ 值提取。基于上述分析可以得出，Count Valid Index Num 可以确保当 Flag Count 处于 1 状态时，搜索 Valid B Index 不会错误地将 $b_1$ 选为该状态所需的 $B$ 值。

因此，与基于值的稀疏方案相比，SWAB SPad 不需要提取大量输入激活数据，只需根据索引选择少量 $B$ 值即可完成 8 通道激活和权重的计算。这种稀疏提取方法消耗的 LUT 资源非常少，并且可以扩展到任意精度的权重数据，具有很高的可配置性。

**表 2.** 不同稀疏处理单元的硬件比较。

| 资源 | SIMO SPad [27] | SWAB SPad | 节省比例 |
| --- | ---: | ---: | ---: |
| LUT | 2487 | 1728 | 30.52% |
| FF | 2846 | 1024 | 64.02% |
| 用作存储器的 LUT | 34 | 32 | 5.88% |

### 3.4 五级流水的高效 MAC 模块

用于比特级稀疏的高效 MAC 架构是提高加速器性能的关键。本节提出了一种 MAC 模块的五级计算方法，以更少的资源实现复杂的比特级稀疏计算，从而获得良好的时序并大幅提高加速器整体性能。

![图7 五级流水 MAC](fig7.png)

**图 7.** 五级流水 MAC。

**符号恢复：** 图 7 的第 1 步展示了 MAC 模块的符号恢复过程。如 3.1 节所述，为了在实现比特级稀疏的同时获得高精度 CNN 模型，权重被量化并分为三部分： $B$、 $V$ 和 Signs_x。这意味着 $B$ 与 $V$ 的乘累加结果仅表示量化权重的绝对值，因此需要使用 Signs_x 将其恢复为实际值。根据图 4，对 8 通道权重应用比特级稀疏后，非零列 $V_{\mathrm{validCol}}$ 需要依次与 8 通道激活值进行按位与。因此，在执行与操作之前，必须利用每个权重的符号将激活值转换为正确的有符号值，以确保最终结果的正确性。

**与阵列：** 转换 8 通道激活值的符号后，需要将它们与对 8 通道权重应用比特级稀疏后得到的非零列 $V_{\mathrm{validCol}}$ 进行按位与。每个通道的激活值分别与 $V_{\mathrm{validCol}}$ 中的相应位进行按位与。8 通道激活值的复用次数取决于比特级稀疏程度。在图 4 中，对 8 通道权重应用比特级稀疏后得到四个 $V_{\mathrm{validCol}}$。因此，8 通道激活值在第 2 步中需要复用四次。

**三级加法树：** 为了减小关键路径延迟并提高 MAC 模块内的吞吐率，设计了三级加法树。如图 7 的第 3 步所示，第一级使用 8 个寄存器，第二级使用 4 个寄存器，第三级使用 2 个寄存器。通过这种流水方式，7 次加法被分为三个时钟周期实现，从而减小关键路径延迟并提高效率。

**后处理：** 来自三级加法树的结果在进行最后的乘累加处理之前需要进一步处理。首先需要执行截断操作；本文采用文献 [34] 中的 DSP 优化方法，一个 DSP 执行两次乘法，且 $B$ 的位宽为 8 位。因此，需要将三级加法树的结果从 13 位截断为 9 位。其次，截断后对操作数执行绝对值操作，并将低 8 位送入 DSP 进行乘累加计算。

**乘累加：** 第 5 步对后处理输出的两个 8 位无符号数执行乘累加操作。乘法在 DSP 内部完成，而加法在外部完成，因为需要使用第 4 步 Abs 操作获得的符号位来恢复乘法结果的符号。通过乘累加，一个 DSP 可以同时处理两个 8 位有符号数的运算，大大提高了其效率。

### 3.5 比特级混合位宽稀疏

混合比特 CNN 在模型大小、精度和边缘设备推理性能方面优于 8 位定点量化 CNN [35,36]，但可能会降低网络精度。此外，大多数利用 DSP 实现混合精度的架构仅支持 4 位和 8 位混合。因此，支持全精度混合比特量化和比特级稀疏具有重要意义。

如 3.4 节所述，MAC 模块不限制权重的位宽。实际上，权重可以量化到任意精度。对图 4 所示的 8 通道权重应用比特级稀疏方法后，得到的非零列 $V_{\mathrm{validCol}}$ 均为 8 位。可以观察到， $V_{\mathrm{validCol}}$ 的位宽由参与比特级稀疏的权重通道数决定，而与权重本身的量化级别无关。因此，对于 1 到 8 位量化的权重，本文提出的 MCBS 均可用于比特级稀疏。实际上，在不跳过零列的情况下，对 8 通道 8 位权重应用 MCBS 方法进行比特级稀疏后，得到 8 个 $V_{\mathrm{validCol}}$；而对 8 通道 4 位权重应用 MCBS 方法进行比特级稀疏后，仅得到 4 个 $V_{\mathrm{validCol}}$。因此，在实现比特级稀疏并跳过零列后，可以认为 $V_{\mathrm{validCol}}$ 的数量代表 8 通道权重的实际量化位宽。

本文采用 8/4 混合比特量化方法训练 CNN，其中第一层和全连接层为 8 位，其余卷积层为 4 位。这种混合比特量化方法不仅取得了优异的精度，而且显著减小了 CNN 模型的规模。经过 MCBS 处理后，8/4 混合比特量化权重在加速器上计算时的实际位宽范围为 1 到 8 位。图 8(a) 展示了在 ResNet50 中，经 8/4 混合量化和 MCBS 方法处理后，整个神经网络所有 8 通道中权重实际量化位宽的比例。因此，本研究设计的 MAC 单元实际支持 1 到 8 位的混合位宽计算，展现出优异的精度可配置性。

![图8 经 MCBS 比特稀疏后 CNN 的真实量化位宽](fig8.png)

**图 8.** 经 MCBS 比特稀疏后 CNN 的真实量化位宽：(a) ResNet50；(b) VGG16。

### 3.6 高效的数据复用与传输方法

本文采用按列稀疏的 8 通道权重作为比特级稀疏方案。为了高效复用激活和权重数据，并解决比特级稀疏导致的权重数据工作负载不均衡问题，本节提出一种融合移位寄存器和异步 FIFO 组的方法。由于权重以 8 通道为一组进行稀疏化，稀疏后的非零列 $V_{\mathrm{validCol}}$ 为 8 位，需要相同位置的 8 通道输入激活值在 MAC 单元中执行与操作。一个 MAC 单元可以同时处理 2 组 8 通道权重和激活值的计算。一个处理单元（PE）设计有 7 个 MAC 单元。因此，每次需要向 PE 单元传输 8 通道输入激活值。计算核心模块包含 32 个 PE 单元，它们共享相同的激活数据，分别与不同的卷积核执行卷积计算。

为了复用输入激活并减少内存访问次数，本文设计了移位寄存器组。在高度（H）方向上，移位寄存器组根据卷积步长和核大小移动，以选择 14 个 8 通道输入激活值，如图 9 所示。在卷积核大小为 3、步长为 1 的情况下，通过在高度 $H=16$ 的输入特征图上将寄存器组移位三次，可以获得计算一个中间值所需的输入激活值。传输到移位寄存器组的输入激活数据按高度、通道和宽度的顺序遍历。

![图9 使用移位寄存器和 32 个异步 FIFO 的数据复用与传输](fig9.png)

**图 9.** 使用移位寄存器和 32 个异步 FIFO 的数据复用与传输。

由 3.1 节可知，量化稀疏权重的数据格式由 $V_{\mathrm{validCol}}$、 $B$ 和 Signs_x 组成，此外还有用于 SWAB SPad 的 Valid B Index。每个滤波器有一组 $B$，因此 $B$ 只需传输一次并由 PE 单元暂存。权重按高度、通道、宽度的顺序遍历。如图 4 所示，每 8 个通道的权重包含多个有效列 $V_{\mathrm{validCol}}$，以及一个 Signs_x 和一个 Valid B Index。

尽管本文采用的 MCBS 方法能够在一定程度上缓解工作负载不均衡，但不同滤波器的 Valid B Index 数量仍存在差异，这可能导致 32 个 PE 单元之间的计算异步。为了允许 32 个 PE 单元异步计算，本文在移位寄存器组之后为输入激活和权重数据设计了 32 个 FIFO，确保每个 PE 单元在执行异步计算时都能获得所需数据。

根据图 9 可以看出，32 个激活异步 FIFO 的输入端口共享 896 位位宽（14 组 8 通道输入激活，8 位线性量化），输出端口异步读出。权重异步 FIFO 的输入为 32 个滤波器的数据，其中 $B$ 和 Valid B Index 由两组 32 个 FIFO 传输，而 Valid B Index 和 Signs_x 合并为 16 位数据，由第三组 32 个 FIFO 传输。

同时，为了保证数据传输的连续性，在离线情况下，使用 MCBS 比特稀疏后的权重通过补零使 FIFO 数据传输同步，并确保当下一组 32 个卷积核数据到达时，上一组数据已经完成计算。

为了保证实际部署的实时适应性和鲁棒性，每个网络的所有稀疏权重都会在离线状态下使用 MCBS 方法进行压缩和补零。同时，根据整个网络不同层权重的最大稀疏率，设置适当的 FIFO 深度，以消除负载不均衡的影响并确保网络稳定运行。

移位寄存器与异步 FIFO 的融合方法支持卷积步长 1 和 2、卷积核大小 1 到 7，并支持大多数 CNN 配置。

## 4 系统架构

图 10 展示了本文设计的 CNN 加速器系统框图。Top Controller 作为整体控制器，负责读取和解码从 CPU 传输的指令，并控制其他模块。压缩后的权重数据在 PC 端离线生成，按宽度、通道和高度的顺序排序，然后写入外部存储器 DDR。Ifmap Buffer 模块和 Weight Buffer 模块从 DDR 读取数据，并通过数据传输模块将数据传输到计算核心，数据传输模块包括移位寄存器组和异步 FIFO 组。计算核心包含 32 个 PE 单元，它们异步共享相同的输入激活，接收来自 32 个不同滤波器的权重数据。每个滤波器由 7 个 MAC 模块复用。每个 MAC 模块使用优化的 DSP，可同时执行两次乘法。因此，计算核心一次最多可计算 $32\times14$ 个输出特征图（ofmap）。该加速器采用 8 通道权重比特级稀疏方法，并设计了专用 MAC 模块，有效支持 1 到 8 位混合精度比特级稀疏卷积计算。最后三个模块包括 Psum 缓冲、批归一化和激活（BN+ACT），它们生成最终结果。这些结果随后依次写入 Ofmap Buffer 模块，再传输到 DDR 存储器，供后续卷积层使用。

![图10 原型系统框图](fig10.png)

**图 10.** 原型系统框图。

## 5 评估

### 5.1 评估设置

本文提出的加速器使用 Verilog HDL 语言在 Xilinx ZC706 FPGA 板上实现，仿真和综合工具为 Vivado 2022.2。实现后时钟频率为 200 MHz，集群中共有 $32\times7$ 个 MAC 计算单元。每个 DSP 每时钟周期可计算两次 8 位乘法，因此总计算并行度为 448。加速器的峰值性能为 179.2 GOPS。首先，我们在不同稀疏条件下测试了采用 VGG16 和 ResNet50 的加速器性能，其中 VGG16 包含 13 个卷积层、5 个池化层和 3 个全连接层，ResNet50 包含 53 个卷积层、12 个残差层、2 个池化层和 1 个全连接层；然后进一步与现有最先进工作进行评估比较。

### 5.2 不同稀疏度和量化下的卷积评估

我们分别对 VGG16 和 ResNet50 进行了 8 位定点量化和 8/4 混合比特量化。这里 8/4 混合比特是指除第一层和全连接层为 8 位外，所有卷积层均为 4 位。对于 8 位量化，应用多通道比特级稀疏后，VGG16 和 ResNet50 的稀疏率分别为 20% 和 17%，实际性能分别达到约 218 GOPS 和 172 GOPS，均非常接近峰值性能（179.2 GOPS）。执行 4/8 混合精度量化后，VGG16 和 ResNet50 的稀疏率分别降至 15% 和 13%。然而，实际性能几乎翻倍，分别达到约 403.74 GOPS 和 312.23 GOPS。

如 3.5 节所述，用于比特级稀疏的 MCBS 方法不仅实现了显著的 RSR，而且改变了权重的实际位宽。例如，采用 8/4 混合比特量化的 VGG16，如图 8(b) 所示，在使用 MCBS 方法时实际包含 1–8 位的数据。因此，本文提出的加速器实际支持 1 到 8 位的混合比特计算。为了更直观地展示加速器在不同位宽下的性能，我们使用 ResNet50 和 VGG16 模型对加速器进行了详细测试。我们计算了 VGG16 和 ResNet50 中 10 个代表性卷积层在 MCBS 和 Non-MCBS 下的平均实际位宽，然后测试并比较了它们在 4 位固定和 8 位固定量化策略下的性能，如图 11 和图 12 所示。

图 11(a) 和 (b) 展示了使用 4 位固定量化和 8 位固定量化训练的 VGG16 多个层的性能和平均位宽，其中包括应用 MCBS 方法进行比特级稀疏后的结果。从图中可以看出，应用 MCBS 方法后，卷积层相比 Non-MCBS 具有更小的位宽，从而获得更高的性能。然而，由于本文使用非线性量化算法 BSLQ 训练 $B$，使其尽可能拟合权重以提高网络精度， $B$ 组合 $V$ 的有效位不会主要集中在低位，而是均匀分布，这导致比特级稀疏下的稀疏率不是很高，各层平均位宽相对于 Baseline 的降低并不显著。然而，在 MCBS 方法下，即使在有限的稀疏率内，性能仍能得到良好提升。在 4 位情况下，每层平均位宽降至 3.17 位，平均性能提升至 417.82 GOPS。此外，第一层的平均位宽降至 2.41 位，性能为 478.47 GOPS，相比 Non-MCBS 提高了 130.73 GOPS（478.47 GOPS − 347.74 GOPS），如图 11(a) 所示。在 8 位情况下，每层平均位宽降至 6.15 位，平均性能提升至 221.30 GOPS，如图 11(b) 所示。

![图11 VGG16 的性能与平均位宽](fig11.png)

**图 11.** 性能与平均位宽：(a) VGG16 固定 4/8 位；(b) VGG16 固定 8 位。

为了进一步探索 MCBS 方法的优势，在 FPGA 开发板上使用 MCBS 方法实现 VGG16 后，我们将本工作的硬件资源消耗和性能与最新使用非稀疏方法提升性能的工作进行了比较，如表 3 所示。文献 [23] 采用神经架构搜索（NAS）生成高精度多位宽网络，可以显著减小网络规模。文献 [37] 提出了名为 Agamotto 的软硬件协同设计框架，可以为 CNN 找到最佳硬件设计方案。文献 [38] 采用基于快速傅里叶变换（FFT）的改进架构，大大简化了 CNN 计算。文献 [33] 提出了一种激活和权重同时混合位宽量化的方法，大大提高了加速器吞吐率。尽管上述工作能够从各个方面提高 CNN 加速器的性能，但它们也消耗大量硬件资源。例如，文献 [38] 实现了 7.65 的 DSP 效率，但消耗了 1093k LUT 和 2160k FF。本文采用的 MCBS 方法对 BSLQ 方法量化的 CNN 执行比特级稀疏，仅消耗 132.97k LUT 和 201.277k FF 资源，实现了 403.74 GOPS 的吞吐率和 9.01 的 DSP 效率。此外，在此基础上，进一步压缩网络，例如更低精度量化或剪枝，不需要额外的硬件资源。

**表 3.** 稀疏与稠密 CNN 加速器的性能和资源分析。

| 架构 | Huang'22 TCAS-I [23] | Kim'23 TCAS-I [37] | Meng'24 TCAS-I [38] | Lin'25 CAL [33] | MCBS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 频率 (MHz) | 214 | 200 | 238 | 200 | 200 |
| 加速器类型 | 稠密 | 稠密 | 稠密 | 稠密 | 稀疏 |
| CNN 模型 | VGG16 | VGG16 | VGG16 | VGG16 | VGG16 |
| KLUT | 216.24 | 814 | 1093 | 167 | 132.97 |
| KFF | 188.82 | 795.41 | 2160 | 213 | 201.27 |
| DSP | 2048 | 2286 | 1536 | 960 | 224 |
| 性能 (GOPS) | 1188.3 | 402 | 2797 | 1403.3 | 403.74 |
| 性能/(DSP·频率) (10⁻³) | 2.7 | 0.88 | 7.65 | 7.30 | 9.01 |

由于 BSLQ 算法能够更灵活地匹配不同层的权重分布，并且在训练过程中加入了正则化，量化 CNN 模型与 32 位浮点全精度相比精度损失非常小。为了进一步探索 BSLQ 的适用性，我们在 CIFAR10、CIFAR100 和 ImageNet 评估数据集上，评估了 ResNet20、ResNet56、ResNet18、ResNet50 和 VGG16 五个 CNN 模型在 8 位和 4/8 位量化后的网络精度，如表 4 所示。这五个 CNN 模型在 8 位和 4/8 位量化下的精度损失均未超过 1.00%，平均精度损失分别为 +0.076% 和 −0.194%。此外，在 ImageNet 数据集上训练时，CNN 模型越大，精度损失越低。如表 4 所示，在 4/8 位量化下使用 BSLQ 时，ResNet18 的精度损失为 0.95%，而 VGG16 的精度相比 32 位浮点基线提高了 0.32%。因此，当将 BSLQ 应用于训练参数规模更大的 CNN 模型时，可以获得更高的精度性能。

**表 4.** CNN 模型精度比较。

| 数据集 | CNN 模型 | 权重 (M) | 方法 | W/A | 精度/变化 (%) |
| --- | --- | ---: | --- | ---: | ---: |
| CIFAR10 | ResNet20 | 1.03 | 全精度 | 32/32 | 91.72 |
| CIFAR10 | ResNet20 | 1.03 | BSLQ | 8/8 | 91.87/+0.15 |
| CIFAR10 | ResNet20 | 1.03 | BSLQ | 4/8 | 91.76/+0.04 |
| CIFAR100 | ResNet56 | 3.25 | 全精度 | 32/32 | 73.41 |
| CIFAR100 | ResNet56 | 3.25 | BSLQ | 8/8 | 72.93/−0.48 |
| CIFAR100 | ResNet56 | 3.25 | BSLQ | 4/8 | 72.66/−0.75 |
| ImageNet | ResNet18 | 44.59 | 全精度 | 32/32 | 69.76 |
| ImageNet | ResNet18 | 44.59 | BSLQ | 8/8 | 69.80/+0.04 |
| ImageNet | ResNet18 | 44.59 | BSLQ | 4/8 | 69.42/−0.34 |
| ImageNet | ResNet50 | 97.49 | 全精度 | 32/32 | 76.12 |
| ImageNet | ResNet50 | 97.49 | BSLQ | 8/8 | 76.22/+0.10 |
| ImageNet | ResNet50 | 97.49 | BSLQ | 4/8 | 75.98/−0.24 |
| ImageNet | VGG16 | 527.82 | 全精度 | 32/32 | 73.38 |
| ImageNet | VGG16 | 527.82 | BSLQ | 8/8 | 73.95/+0.57 |
| ImageNet | VGG16 | 527.82 | BSLQ | 4/8 | 73.70/+0.32 |

![图12 ResNet50 的性能与平均位宽](fig12.png)

**图 12.** 性能与平均位宽：(a) ResNet50 固定 4/8 位；(b) ResNet50 固定 8 位。

### 5.3 与最先进工作的比较

为了进一步比较，本文还将所提出的设计与相关最先进工作进行了比较。详细性能如表 5 所示。所提出的 CNN 加速器部署在 FPGA 上，支持 1–8 位混合精度和比特级稀疏。它在两个经典 CNN（VGG16 和 ResNet50）上进行了测试，展现出高性能和 DSP 效率。在支持混合精度方面，文献 [23,41] 分别提出了支持 4/8 位和 2/4/8 位精度的混合精度加速器，实现了高吞吐率，但两者都消耗大量 DSP 资源。文献 [27] 提出了一种小型化加速器，支持具有显著稀疏率的混合比特稀疏 CNN；文献 [34] 开发了 DSP 优化方法以进一步提高 DSP 效率，但它仅支持 4/8 位混合精度，并在 VGG16 上仅实现了较低性能（326 GOPS，而本文为 403.74 GOPS）。在稀疏支持方面，文献 [40] 解决了稀疏后数据不规则性导致的负载不均衡问题。文献 [39] 使用混合剪枝方法压缩模型并减少模型精度损失，但本工作的 DSP 效率相对较低（2.43，而本文为 9.01）。文献 [42] 提出了一种用于部署大规模卷积引擎的加速器，将 DSP 效率大幅提高到 6.14（而本文为 6.97），但消耗大量资源，高达 948k LUT（而本文为 132.97k LUT）。

在能效方面，我们的功耗由 Vivado 测量，仿真结果为 3.39 W。ResNet50 和 VGG16 的能效分别为 92.10 GOPS/W 和 119.09 GOPS/W；与工作 [27,34] 相比，我们在 ResNet50 上实现了 1.40 倍和 1.20 倍的能效提升。与工作 [23,34,39] 相比，我们在 VGG16 上实现了 1.22 倍–8.87 倍的能效提升。

在 DSP 效率方面，所提出的加速器同时支持 1–8 位混合精度和比特级稀疏，超越了现有工作。与工作 [27,34,41] 相比，我们设计的硬件加速器在 ResNet50 上实现了 2.4 倍–2.95 倍的 DSP 效率。与工作 [23,27,34,39,40,42] 相比，它实现了 1.47 倍–5.36 倍的 DSP 效率，且神经网络精度性能优于其他工作。

在网络精度方面，本文采用非线性量化算法 BSLQ，适用于任意比特精度的网络权重。在 ImageNet 数据集上的实验表明，BSLQ 在 ResNet 和 VGG16 等各种神经网络结构上表现良好，在精度方面优于其他工作。在 4/8 位混合量化情况下，与全精度网络相比，ResNet50 的精度仅下降 0.12%，而 VGG16 的精度提高了 0.32%。

在稀疏技术适用性方面，本文使用 MCBS 方法实现比特级稀疏。有效列 $V_{\mathrm{validCol}}$ 越少，8 通道权重和激活值的计算周期数越少，吞吐率越高。因此，文献 [27,39,40,42] 采用的结构化和非结构化剪枝方法应用于我们的加速器时，可以提高零权重比例，进一步减少有效列 $V_{\mathrm{validCol}}$ 的数量，并提高加速器的整体吞吐率。此外，使用这些稀疏技术不需要修改硬件设计，也不会带来额外的资源消耗。

**表 5.** 与其他设计方案的比较。

| 架构 | Chang'21 TCAS-I [39] | Yang'22 TVLSI [40] | Hu'22 TCAS-II [34] (ResNet50) | Hu'22 TCAS-II [34] (VGG16) | Huang'22 TCAS-I [23] | Sun'22 FPGA [41] | Hu'23 TCAS-II [27] (ResNet50) | Hu'23 TCAS-II [27] (VGG16) | Meng'24 TCAS-II [42] | 本文 (ResNet50) | 本文 (VGG16) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 平台 | ZCU102 | XCVU9P | Zynq ZC706 | Zynq ZC706 | ZCU102 | ZCU102 | VCU118 | VCU118 | VCU118 | Zynq ZC706 | Zynq ZC706 |
| 加速器类型 | 稀疏 | 稀疏 | DSP 优化 | DSP 优化 | 精度可缩放 | 精度可缩放 | 稀疏 | 稀疏 | 稀疏 | 稀疏 | 稀疏 |
| 稀疏技术 | 结构化剪枝 | 非结构化剪枝 | 不适用 | 不适用 | 不适用 | 不适用 | 非结构化剪枝 | 非结构化剪枝 | 非结构化剪枝 | 比特级稀疏 | 比特级稀疏 |
| 频率 (MHz) | 300 | 300 | 200 | 200 | 214 | 200 | 200 | 200 | 300 | 200 | 200 |
| 精度 | 定点 8 | 定点 8 | 定点 8 | 定点 8 | 定点 2/4/8 | 定点 4/8 | 定点 4/8 | 定点 4/8 | 定点 8 | 定点 4/8 | 定点 4/8 |
| KLUT | 72 | 514 | 78.98 | 78.98 | 216.24 | 180.1 | 151.33 | 151.33 | 948 | 132.97 | 132.97 |
| BRAM | 851 | 1024 | 168 | 168 | 481 | 440.5 | 259 | 259 | 909 | 518 | 518 |
| KFF | 58 | 451 | 不适用 | 不适用 | 188.82 | 不适用 | 不适用 | 不适用 | 1656 | 201.27 | 201.27 |
| DSPᵃ | 654 | 512 | 448 | 448 | 2048 | 2092 | 533 | 533 | 1024 | 224 | 224 |
| CNN 模型 | VGG16 | VGG16 | ResNet50 | VGG16 | VGG16 | VGG16 | ResNet50 | VGG16 | VGG16 | ResNet50 | VGG16 |
| Top-1 精度 | 92.17% (−0.52%) | 不适用 | 72.23% (−2.03%) | 69.43% (−0.51%) | 73.40% (−0.50%) | 77.25% (−0.37%) | 73.80% (−1.37%) | 69.72% (−0.22%) | 不适用 | 75.98% (−0.12%) | 73.70% (+0.32%) |
| 性能ᵇ (GOPS) | 477.65 | 862.16 | 241.2 | 326 | 1188.3 | 891.4 | 307.82 | 622.84 | 1884.88 | 312.23 | 403.74 |
| 性能/(DSP·频率) (10⁻³) | 2.43 | 5.61 | 2.36 | 3.64 | 2.7 | 2.84 | 2.89 | 5.84 | 6.14 | 6.97 | 9.01 |
| 能效 (GOPS/W) | 13.43 | – | 72.26 | 97.66 | 40.63 | 69.10 | 65.70 | 132.94 | – | 92.10 | 119.09 |

ᵃ DSP 数量根据卷积阵列计算。例如，我们的 DSP 数量 224 = 288（总架构）− 64（BN 模块）。

ᵇ 实际性能反映稀疏算法的优势，通过将实际处理时间除以稠密 CNN 的总工作量计算得到。

> 注：对于同时测试 ResNet50 和 VGG16 的架构，两个模型列共享同一组硬件资源数据；原表中该部分为合并单元格。

## 6 结论

本文提出了一种支持比特级稀疏（BLS）和混合比特位宽的 CNN 加速器。所提出的比特级稀疏学习量化器（BSLQ）不仅在权重被量化到低精度时保持良好的精度，而且可用于比特级稀疏。所提出的多通道比特级稀疏（MCBS）方法无需稀疏增强技术即可实现 20% 的稀疏率，且不影响精度。同时，该方法所需的索引数量相比传统的基于值或比特级稀疏方法显著减少，从而降低了硬件资源消耗。此外，提出了稀疏权重任意基暂存器（SWAB SPad）来解决比特级稀疏的数据提取问题，它比以往针对激活设计的数据暂存器更简单、更高效。所提出的结合移位寄存器和异步 FIFO 的数据传输模块高效地复用了数据，并解决了比特级稀疏引起的计算不均衡问题。实验结果表明，本文提出的加速器相比其他最先进的基于 FPGA 的设计具有更高的硬件效率。

## CRediT 作者贡献声明

**Xianghong Hu：** 写作—审阅与编辑，写作—初稿。**Shansen Fu：** 可视化、验证、软件、方法学、数据管理。**Yuanmiao Lin：** 可视化、验证。**Xueming Li：** 可视化、验证、概念化。**Chaoming Yang：** 验证、软件。**Rongfeng Li：** 可视化、验证。**Hongmin Huang：** 资源。**Shuting Cai：** 调查、经费获取、概念化。**Xiaoming Xiong：** 资源、项目管理。

## 利益冲突声明

作者声明以下可能被视为潜在竞争利益的财务利益/个人关系：Xiaoming Xiong 报告广东工业大学提供了财务支持。Xiaoming Xiong 报告与广东工业大学存在包括雇佣关系在内的关系。如果还有其他作者，他们声明没有已知的可能影响本文所报告工作的竞争性财务利益或个人关系。

## 数据可用性

数据可应要求提供。

## 参考文献

[1] J. Gutiérrez-Zaballa, K. Basterretxea, J. Echanobe, Evaluating single event upsets in deep neural networks for semantic segmentation: An embedded system perspective, J. Syst. Archit. 154 (2024) 103242.

[2] H. Wang, L. Li, Y. Cui, N. Wang, F. Shen, T. Wei, MBSNN: A multi-branch scalable neural network for resource-constrained IoT devices, J. Syst. Archit. 142 (2023) 102931.

[3] X. Dai, G. Lu, J. Shen, S. Huang, T. Wei, Homogeneous teacher based buffer knowledge distillation for tiny neural networks, J. Syst. Archit. 148 (2024) 103078.

[4] A. Gholami, S. Kim, Z. Dong, Z. Yao, M.W. Mahoney, K. Keutzer, A survey of quantization methods for efficient neural network inference, in: Low-Power Computer Vision, Chapman and Hall/CRC, 2022, pp. 291–326.

[5] C. Tang, K. Ouyang, Z. Wang, Y. Zhu, W. Ji, Y. Wang, W. Zhu, Mixed-precision neural network quantization via learned layer-wise importance, in: European Conference on Computer Vision, Springer, 2022, pp. 259–275.

[6] T. Liang, J. Glossner, L. Wang, S. Shi, X. Zhang, Pruning and quantization for deep neural network acceleration: A survey, Neurocomputing 461 (2021) 370–403.

[7] D. Yang, N. He, X. Hu, Z. Yuan, J. Yu, C. Xu, Z. Jiang, Post-training quantization for re-parameterization via coarse & fine weight splitting, J. Syst. Archit. 147 (2024) 103065.

[8] G. Li, X. Ma, Q. Yu, L. Liu, H. Liu, X. Wang, CoAxNN: Optimizing on-device deep learning with conditional approximate neural networks, J. Syst. Archit. 143 (2023) 102978.

[9] B. Wu, T. Yu, K. Chen, W. Liu, Edge-side fine-grained sparse CNN accelerator with efficient dynamic pruning scheme, IEEE Trans. Circuits Syst. I. Regul. Pap. (2024).

[10] Q. Yang, H. Li, BitSystolic: A 26.7 TOPS/W 2b~8b NPU with configurable data flows for edge devices, IEEE Trans. Circuits Syst. I. Regul. Pap. 68 (3) (2020) 1134–1145.

[11] W. Mao, L. Dai, K. Li, Q. Cheng, Y. Wang, L. Du, S. Luo, M. Huang, H. Yu, An energy-efficient mixed-bitwidth systolic accelerator for NAS-optimized deep neural networks, IEEE Trans. Very Large Scale Integr. (VLSI) Syst. 30 (12) (2022) 1878–1890.

[12] Y. Ou, W.-H. Yu, K.-F. Un, C.-H. Chan, Y. Zhu, A 119.64 GOPs/W FPGA-based ResNet50 mixed-precision accelerator using the dynamic DSP packing, IEEE Trans. Circuits Syst. II: Express Briefs (2024).

[13] A. Gondimalla, N. Chesnut, M. Thottethodi, T. Vijaykumar, SparTen: A sparse tensor accelerator for convolutional neural networks, in: Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture, 2019, pp. 151–165.

[14] G. Li, W. Xu, Z. Song, N. Jing, J. Cheng, X. Liang, Ristretto: An atomized processing architecture for sparsity-condensed stream flow in cnn, in: 2022 55th IEEE/ACM International Symposium on Microarchitecture, MICRO, IEEE, 2022, pp. 1434–1450.

[15] H. Lu, L. Chang, C. Li, Z. Zhu, S. Lu, Y. Liu, M. Zhang, Distilling bit-level sparsity parallelism for general purpose deep learning acceleration, in: MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture, 2021, pp. 963–976.

[16] Y. Yang, J.S. Emer, D. Sanchez, ISOSceles: Accelerating sparse CNNs through inter-layer pipelining, in: 2023 IEEE International Symposium on High-Performance Computer Architecture, HPCA, IEEE, 2023, pp. 598–610.

[17] C. Zhu, K. Huang, S. Yang, Z. Zhu, H. Zhang, H. Shen, An efficient hardware accelerator for structured sparse convolutional neural networks on FPGAs, IEEE Trans. Very Large Scale Integr. (VLSI) Syst. 28 (9) (2020) 1953–1965.

[18] C. Yang, Y. Meng, J. Xi, S. Xiang, J. Wang, K. Mei, WRA-SS: A high-performance accelerator integrating winograd with structured sparsity for convolutional neural networks, IEEE Trans. Very Large Scale Integr. (VLSI) Syst. (2023).

[19] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han, Smoothquant: Accurate and efficient post-training quantization for large language models, in: International Conference on Machine Learning, PMLR, 2023, pp. 38087–38099.

[20] H. Kal, H. Choi, I. Jeong, J.-S. Yang, W.W. Ro, A convertible neural processor supporting adaptive quantization for real-time neural networks, J. Syst. Archit. 145 (2023) 103025.

[21] P. Judd, J. Albericio, T. Hetherington, T.M. Aamodt, A. Moshovos, Stripes: Bit-serial deep neural network computing, in: 2016 49th Annual IEEE/ACM International Symposium on Microarchitecture, MICRO, IEEE, 2016, pp. 1–12.

[22] J. Lee, C. Kim, S. Kang, D. Shin, S. Kim, H.-J. Yoo, UNPU: An energy-efficient deep neural network accelerator with fully variable weight bit precision, IEEE J. Solid-State Circuits 54 (1) (2018) 173–185.

[23] M. Huang, Y. Liu, C. Man, K. Li, Q. Cheng, W. Mao, H. Yu, A high performance multi-bit-width booth vector systolic accelerator for NAS optimized deep learning neural networks, IEEE Trans. Circuits Syst. I. Regul. Pap. 69 (9) (2022) 3619–3631.

[24] W. Sun, Z. Zou, D. Liu, W. Sun, S. Chen, Y. Kang, Bit-balance: Model-hardware co-design for accelerating nns by exploiting bit-level sparsity, IEEE Trans. Comput. (2023).

[25] A. Li, H. Mo, W. Zhu, Q. Li, S. Yin, S. Wei, L. Liu, BitCluster: Fine-grained weight quantization for load-balanced bit-serial neural network accelerators, IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst. 41 (11) (2022) 4747–4757.

[26] P. Zhao, L. Chang, J. Zeng, L. Wu, L. Zhou, J. Zhou, HISPOC: A high-performance irregular activation sparsity-aware point cloud network accelerator, IEEE Trans. Circuits Syst. II: Express Briefs (2023).

[27] X. Hu, X. Liu, Y. Liu, H. Zhang, X. Huang, X. Guan, L. Liang, C.Y. Tsui, X. Xiong, K.-T. Cheng, A tiny accelerator for mixed-bit sparse CNN based on efficient fetch method of simo SPad, IEEE Trans. Circuits Syst. II: Express Briefs 70 (8) (2023) 3079–3083.

[28] Y. Gao, K. Zhang, S. Jia, BEM: Bit-level sparsity-aware deep learning accelerator with efficient booth encoding and weight multiplexing, in: 2022 IEEE 4th International Conference on Circuits and Systems, ICCS, IEEE, 2022, pp. 187–194.

[29] J. Yang, Z. Zhang, Z. Liu, J. Zhou, L. Liu, S. Wei, S. Yin, Fusekna: Fused kernel convolution based accelerator for deep neural networks, in: 2021 IEEE International Symposium on High-Performance Computer Architecture, HPCA, IEEE, 2021, pp. 894–907.

[30] M. Shi, V. Jain, A. Joseph, M. Meijer, M. Verhelst, BitWave: Exploiting column-based bit-level sparsity for deep learning acceleration, in: 2024 IEEE International Symposium on High-Performance Computer Architecture, HPCA, IEEE, 2024, pp. 732–746.

[31] Y.-H. Chen, T.-J. Yang, J. Emer, V. Sze, Eyeriss v2: A flexible accelerator for emerging deep neural networks on mobile devices, IEEE J. Emerg. Sel. Top. Circuits Syst. 9 (2) (2019) 292–308.

[32] D. Zhang, J. Yang, D. Ye, G. Hua, Lq-nets: Learned quantization for highly accurate and compact deep neural networks, in: Proceedings of the European Conference on Computer Vision, ECCV, 2018, pp. 365–382.

[33] Y. Lin, S. Fu, X. Li, C. Yang, R. Li, H. Huang, X. Hu, S. Cai, X. Xiong, A DSP-based precision-scalable MAC with hybrid dataflow for arbitrary-basis-quantization CNN accelerator, IEEE Comput. Archit. Lett. (2025).

[34] X. Hu, X. Li, H. Huang, X. Zheng, X. Xiong, Tinna: A tiny accelerator for neural networks with efficient dsp optimization, IEEE Trans. Circuits Syst. II: Express Briefs 69 (4) (2022) 2301–2305.

[35] K. Wang, Z. Liu, Y. Lin, J. Lin, S. Han, Haq: Hardware-aware automated quantization with mixed precision, in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 8612–8620.

[36] Z. Zhou, X. Duan, J. Han, A design framework for generating energy-efficient accelerator on FPGA toward low-level vision, IEEE Trans. Very Large Scale Integr. (VLSI) Syst. (2024).

[37] D. Kim, S. Jeong, J.-Y. Kim, Agamotto: A performance optimization framework for CNN accelerator with row stationary dataflow, IEEE Trans. Circuits Syst. I. Regul. Pap. 70 (6) (2023) 2487–2496.

[38] Y. Meng, J. Wu, S. Xiang, J. Wang, J. Hou, Z. Lin, C. Yang, A high-throughput and flexible CNN accelerator based on mixed-radix FFT method, IEEE Trans. Circuits Syst. I. Regul. Pap. (2024).

[39] X. Chang, H. Pan, W. Lin, H. Gao, A mixed-pruning based framework for embedded convolutional neural network acceleration, IEEE Trans. Circuits Syst. I. Regul. Pap. 68 (4) (2021) 1706–1715.

[40] C. Yang, Y. Meng, K. Huo, J. Xi, K. Mei, A sparse CNN accelerator for eliminating redundant computations in intra-and inter-convolutional/pooling layers, IEEE Trans. Very Large Scale Integr. (VLSI) Syst. 30 (12) (2022) 1902–1915.

[41] M. Sun, Z. Li, A. Lu, Y. Li, S.-E. Chang, X. Ma, X. Lin, Z. Fang, Film-qnn: Efficient fpga acceleration of deep neural networks with intra-layer, mixed-precision quantization, in: Proceedings of the 2022 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays, 2022, pp. 134–145.

[42] Y. Meng, S. Xiang, J. Wang, J. Hou, C. Yang, ALSCA: A large-scale sparse CNN accelerator using position-first dataflow and input channel merging approach, IEEE Trans. Circuits Syst. II: Express Briefs (2024).
