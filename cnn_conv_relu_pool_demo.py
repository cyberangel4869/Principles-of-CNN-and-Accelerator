# -*- coding: utf-8 -*-
"""
CNN 单轮“卷积 → 激活 → 池化”运算演示（基于 NumPy 矩阵运算库）
==============================================================

输入：10×10 的 0/1 二值矩阵（示意手写数字 “1”）
卷积：3×3 卷积核，步幅 stride=1，无填充 padding=0  -> 8×8
激活：ReLU (max(0, x))                              -> 8×8
池化：2×2 最大池化，步幅 stride=2                   -> 4×4

按“算子用矩阵乘法构造”的思路实现：
1. 卷积：im2col 展开 + 矩阵乘法
       Y = np.matmul(W_row, X_col)
   其中 W_row = K.reshape(1, 9)，X_col 形状为 (9, 64)。
2. ReLU：用对角 0/1 掩码矩阵做矩阵乘法
       D = np.diag((y_flat > 0).astype(float))
       y_relu = np.matmul(D, y_flat)
3. 最大池化：用 argmax 选择矩阵做矩阵乘法
       P 每行恰有一个 1，指向窗口内最大值位置
       y_pool = np.matmul(P, a_flat)

依赖：
    pip install numpy
运行：
    python3 cnn_conv_relu_pool_demo.py
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def fmt(v):
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):>3d}"
    return f"{v:>6.2f}"


def show_matrix(A, title, indent="  "):
    A = np.asarray(A)
    print(f"{indent}{title}  ({A.shape[0]}x{A.shape[1]}):")
    for row in A:
        print(indent + "[" + " ".join(fmt(v) for v in row) + "]")
    print()


# ---------------------------------------------------------------------------
# 算子 1：im2col + 矩阵乘法实现卷积
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 算子 2：ReLU —— 用对角掩码矩阵做矩阵乘法
# ---------------------------------------------------------------------------
def relu_matmul(Y):
    """
    将输入矩阵中小于0的元素置0,其余的保持
    
    ReLU(y) = max(0, y)。
    构造对角矩阵 D = diag(d_1, ..., d_n)，其中 d_i = 1 (y_i > 0) 或 0 (y_i <= 0)，
    则 y_relu = D · y（列向量），即矩阵乘法实现。
    """
    Y = np.asarray(Y, dtype=np.float64)
    flat = Y.reshape(-1)#展开为行向量
    mask = (flat > 0).astype(np.float64)#逐一比较得到布尔数组，并转化为浮点数组，得到只含0.0和1.0的行向量
    D = np.diag(mask)#用向量构造对角线矩阵
    relu_vec = np.matmul(D, flat)                     # (n,)
    return relu_vec.reshape(Y.shape), D, mask


# ---------------------------------------------------------------------------
# 算子 3：最大池化 —— 用 argmax 选择矩阵做矩阵乘法
# ---------------------------------------------------------------------------
def max_pool2x2_matmul(Y, stride=2):
    """
    2×2 最大池化，stride=2。
    对每个池化窗口，构造一行选择向量，只在窗口内最大值对应的全局位置为 1，
    其余为 0；把所有窗口的选择向量叠成矩阵 P，则 y_pool = P · y_flat。
    """
    Y = np.asarray(Y, dtype=np.float64)
    H, W = Y.shape
    k = 2
    H_out = (H - k) // stride + 1
    W_out = (W - k) // stride + 1
    n = H * W
    flat = Y.reshape(-1)

    P = np.zeros((H_out * W_out, n), dtype=np.float64)
    argmax_positions = []

    for pi in range(H_out):
        for pj in range(W_out):
            positions = [
                (pi * stride + u) * W + (pj * stride + v)
                for u in range(k)
                for v in range(k)
            ]
            # np.argmax 在并列时返回第一个最大值的位置
            local_best = int(np.argmax(flat[positions]))
            best_pos = positions[local_best]
            out_idx = pi * W_out + pj
            P[out_idx, best_pos] = 1.0
            argmax_positions.append((best_pos // W, best_pos % W))

    pool_vec = np.matmul(P, flat)
    return pool_vec.reshape(H_out, W_out), P, argmax_positions


# ---------------------------------------------------------------------------
# 主流程：10×10 二值输入 → 卷积 → ReLU → 最大池化
# ---------------------------------------------------------------------------
def main():
    # 10×10 二值输入（示意手写数字 “1”，笔画位于第 3、4 列，底部有一横）
    X = np.array([
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
    ], dtype=np.float64)

    # 3×3 垂直边缘检测卷积核：
    #   左侧 +1，右侧 -1 —— 当窗口内“左 1 右 0”时响应为正，检测笔画左边缘
    K = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1],
    ], dtype=np.float64)

    print("=" * 72)
    print("输入：10×10 二值矩阵 X（0/1 手写数字示意）")
    print("=" * 72)
    show_matrix(X, "X")
    show_matrix(K, "卷积核 K")

    # ---------------- 第 1 步：卷积（im2col + 矩阵乘法） ----------------
    print("=" * 72)
    print("第 1 步：卷积 Y = W_row · X_col   （stride=1, padding=0）")
    print("=" * 72)

    Y, X_col, Ho, Wo = conv2d_matmul(X, K, stride=1, pad=0)
    print(f"im2col 展开后 X_col 形状：{X_col.shape[0]} × {X_col.shape[1]}  "
          f"（9 行 = 3×3 展平，{X_col.shape[1]} 列 = {Ho}×{Wo} 个滑窗位置）")
    print(f"卷积核展平：W_row 形状 {1}×{X_col.shape[0]}")
    print(f"矩阵乘法：Y_vec = np.matmul(W_row, X_col)，形状 {1}×{X_col.shape[1]}，"
          f"重塑为 {Ho}×{Wo}\n")

    # 打印一个位置的完整计算过程，便于手工核对
    i0, j0 = 0, 3
    patch = X[i0:i0 + 3, j0:j0 + 3].reshape(-1)#行优先展开成一维行向量
    k_flat = K.reshape(-1)#行优先展开为一维行向量
    dot = float(np.dot(k_flat, patch))#向量乘法
    print(f"示例：输出位置 ({i0},{j0}) 对应输入窗口 X[{i0}:{i0+3}, {j0}:{j0+3}]")
    print("  窗口展平向量 x_patch =", patch.astype(int).tolist())
    print("  卷积核展平向量 k_flat =", k_flat.astype(int).tolist())
    print(f"  y[{i0},{j0}] = k_flat · x_patch = ",dot)
    show_matrix(Y, "卷积输出 Y（未激活，8×8）")

    # ---------------- 第 2 步：ReLU（对角掩码矩阵乘法） ----------------
    print("=" * 72)
    print("第 2 步：ReLU  y_relu = D · y_flat   （D = diag(1[y>0])）")
    print("=" * 72)
    A, D, mask = relu_matmul(Y)
    n = mask.size
    print(f"把 Y 展平为长度 {n} 的列向量；构造 {n}×{n} 对角掩码矩阵 D，"
          f"对角元 1 的个数 = {int(mask.sum())}，0 的个数 = {n - int(mask.sum())}")
    print(f"卷积输出中的负值共有 {int((Y < 0).sum())} 个，经 ReLU 后全部变为 0。\n")
    show_matrix(A, "ReLU 输出 A（8×8）")

    # ---------------- 第 3 步：最大池化（选择矩阵乘法） ----------------
    print("=" * 72)
    print("第 3 步：2×2 最大池化  y_pool = P · a_flat   （stride=2）")
    print("=" * 72)
    P_pool, P, argmax_pos = max_pool2x2_matmul(A, stride=2)
    print(f"ReLU 输出展平为长度 {A.size} 的列向量；")
    print(f"4×4=16 个池化窗口，构造选择矩阵 P（16×{A.size}），"
          f"每行恰有一个 1，指向窗口内最大值位置。")
    print(f"矩阵乘法结果长度为 {P_pool.size}，重塑为 {P_pool.shape[0]}×{P_pool.shape[1]}。\n")
    show_matrix(P_pool, "池化输出 P_pool（4×4）")

    # 说明每个池化输出对应的窗口最大值坐标（8×8 特征图坐标）
    print("各池化窗口最大值在 8×8 特征图中的坐标 (行,列)：")
    for r in range(P_pool.shape[0]):
        row_txt = []
        for c in range(P_pool.shape[1]):
            br, bc = argmax_pos[r * P_pool.shape[1] + c]
            row_txt.append(f"({br},{bc}) -> {fmt(P_pool[r, c]).strip()}")
        print("  " + "   ".join(row_txt))
    print()

    # ---------------- 汇总 ----------------
    print("=" * 72)
    print("单轮流程汇总")
    print("=" * 72)
    print("  输入 X         : 10×10  (二值 0/1)")
    print("  卷积核 K       : 3×3, stride=1, padding=0")
    print(f"  卷积输出 Y     : {Y.shape[0]}×{Y.shape[1]}   "
          f"(im2col: X_col {X_col.shape[0]}×{X_col.shape[1]}, Y = W_row·X_col)")
    print(f"  ReLU 输出 A    : {A.shape[0]}×{A.shape[1]}   (A = D·y_flat, D 为对角掩码矩阵)")
    print(f"  最大池化输出   : {P_pool.shape[0]}×{P_pool.shape[1]}   "
          f"(y_pool = P·a_flat, 2×2, stride=2)")


if __name__ == "__main__":
    main()
