# 潜在域 Soft Assignment 与 Online Clustering 实验方案


# ——基于 K=2 潜在域与单 K-WAY 判别器的第三阶段实验执行稿

> **用途：交由 Codex 执行。**
>
> 本文档不是实验记录，而是一份可直接执行的论文实验方案。前两个阶段已经确定“潜在域 + 单 K-WAY 判别器”的主线。本阶段同时实现 Soft Assignment 与 Online Clustering，并通过 2×2 消融一次性验证两者的独立与联合贡献，而不是逐个组件重写代码。

## 1. 当前研究主线

```text
原始 MAMDG
  │ 国家域 JP / IN / US
  ▼
多专家 + 多判别器
  │
  │ 国家域是否等价于真正影响泛化的潜在域？
  ▼
第一阶段：潜在域发现
  │ feat1 → 每通道 μ/σ → 256-D style feature
  │ StandardScaler → K-Means/K-Means++
  ▼
K = 2，得到两个潜在域
  │
  ▼
第二阶段：Latent Hard K-WAY
  │ 一个 K=2 Domain Discriminator
  │ GRL + Domain CE
  │ Detection + FAB/Triplet
  ▼
当前基础模型：Hard + Fixed + K-WAY
  │
  ├───────────────┐
  ▼               ▼
Hard → Soft     Fixed → Online
  │               │
  └───────┬───────┘
          ▼
Online Soft K-WAY
```

**本阶段不得改变这条主线。**

只允许研究两个因素：

1. `Hard → Soft`：潜在域标签由 one-hot 改为概率分布；
2. `Fixed → Online`：潜在域中心由第一阶段固定中心改为训练过程中的周期性更新。

以下全部保持不变：

- 数据集、source/target 划分；
- detector、Student；
- feat1 风格特征与 feat3 域对抗特征；
- FAB/Triplet；
- Detection loss；
- K-WAY discriminator 结构；
- GRL；
- optimizer、learning rate、batch size、epoch、输入分辨率；
- 数据增强、checkpoint 选择和评价协议。

---

# 2. 本阶段研究问题

## 2.1 Hard Assignment 是否过度离散？

第一阶段 K-Means 给出：

\[
\hat d_i=\arg\min_k d_{ik},\qquad \hat d_i\in\{0,1\}
\]

因此一个样本即使同时接近两个潜在域，也必须被写成：

\[
[1,0]\quad\text{或}\quad[0,1].
\]

例如：

\[
d_{i0}=5.0,\qquad d_{i1}=5.2
\]

Hard K-Means 仍然只能分配到一个 cluster。

本阶段因此研究：

\[
\boxed{Hard\ Assignment\rightarrow Soft\ Assignment}
\]

核心不是增加专家，而是让 K-WAY discriminator 接收到更准确的潜在域目标分布。

## 2.2 Fixed Center 是否会产生表示滞后？

第一阶段得到：

\[
c_0^{(0)},c_1^{(0)}.
\]

但 Student 在训练过程中持续变化：

\[
F^{(0)}\rightarrow F^{(1)}\rightarrow F^{(2)}\rightarrow\cdots
\]

因此：

\[
z_i^{(t)}=[\mu(feat1_i^{(t)}),\sigma(feat1_i^{(t)})]
\]

也会变化。如果始终使用初始中心，潜在域结构可能逐渐滞后。

因此研究：

\[
\boxed{Fixed\ Centers\rightarrow Online\ Updating}
\]

MMLD 已经采用训练过程中重新提取低层 style features、重新聚类和重新分配 pseudo-domain labels 的思路，并明确指出 domain-discriminative features 会随训练推进而变化；其实现还处理了重新聚类后的 cluster-ID permutation。该工作可作为本项目 Online 部分的重要依据，但本项目的检测框架和单 K-WAY 结构并非 MMLD 的直接复现。

---

# 3. 先验诊断：正式训练前先做，且不需要重新训练

这一步不属于四组正式模型，而是一个 source-only 分析。

## 3.1 目的

第一阶段已经得到很高的聚类稳定性，例如：

\[
ARI=0.9915\pm0.0031.
\]

但：

\[
\text{global clustering stability}
\neq
\text{sample-level assignment certainty}.
\]

因此要回答：

> 现在的两个潜在域是否存在大量处于 cluster boundary 的样本？

如果绝大多数样本高度确定，Soft 的潜在收益可能有限；如果存在较多模糊样本，Soft 就有更强的研究动机。

**无论诊断结果如何，Soft 与 Online 都要实现。诊断只负责解释和后续分析，不负责决定是否实现组件。**

## 3.2 输入

直接使用第一阶段已经保存的：

- 256-D style feature；
- Stage-1 `StandardScaler`；
- K=2 centers。

对于样本 \(i\)：

\[
z_i=Scaler_0(style_i)
\]

计算：

\[
d_{i0}=\|z_i-c_0\|_2^2,\qquad
d_{i1}=\|z_i-c_1\|_2^2.
\]

不得重新 fit scaler。

## 3.3 Distance Margin

定义：

\[
\Delta_i=|d_{i0}-d_{i1}|.
\]

\(\Delta_i\) 越小，越接近潜在域边界；越大，归属越明确。

统计：

- mean / median / std；
- P10 / P25 / P50 / P75 / P90；
- min / max；
- histogram / KDE。

## 3.4 Soft Membership

注意：

\[
\Delta_i
\]

本身不是概率。

采用 Soft K-Means 的标准距离软分配形式：

\[
p_{ik}
=
\frac{\exp(-d_{ik}/\tau)}
{\sum_{j=1}^{K}\exp(-d_{ij}/\tau)}.
\]

其中 \(p_{ik}\) 是样本 \(i\) 对潜在域 \(k\) 的 membership。

第一版采用 source-only、确定性的：

\[
\boxed{\tau_0=\operatorname{median}_i(\Delta_i)}
\]

作为诊断温度。

另做：

\[
\tau\in\{0.5\tau_0,\tau_0,2\tau_0\}
\]

的敏感性分析，只用于诊断，不使用 target mAP 选择温度。

## 3.5 Assignment Confidence 与 Entropy

定义：

\[
p_i^{max}=\max_k p_{ik}
\]

统计：

- \(0.50\le p_{max}<0.60\)
- \(0.60\le p_{max}<0.70\)
- \(0.70\le p_{max}<0.80\)
- \(0.80\le p_{max}<0.90\)
- \(0.90\le p_{max}\le1.00\)

这些区间只用于描述，不作为训练阈值。

同时计算：

\[
H_i=-\sum_k p_{ik}\log p_{ik}.
\]

对于 K=2：

- \([0.5,0.5]\) 的 entropy 最大；
- \([0.99,0.01]\) 的 entropy 很低。

## 3.6 诊断输出

建议：

```text
diagnostic/
├── delta_distribution.png
├── pmax_distribution.png
├── entropy_distribution.png
├── temperature_sensitivity.csv
└── assignment_diagnostics.csv
```

最终输出一张表：

| 指标 | 结果 |
|---|---:|
| Cluster 0 样本数 | ... |
| Cluster 1 样本数 | ... |
| Δ median | ... |
| pmax ≥ 0.90 | ...% |
| 0.80 ≤ pmax < 0.90 | ...% |
| 0.70 ≤ pmax < 0.80 | ...% |
| 0.60 ≤ pmax < 0.70 | ...% |
| pmax < 0.60 | ...% |
| Mean entropy | ... |

---

# 4. Soft Latent-Domain Assignment

## 4.1 核心变化

Soft 只改变：

\[
\boxed{\hat d_i\rightarrow p_i}
\]

不增加 Expert，不恢复多专家结构，不增加 discriminator。

仍然：

\[
\boxed{1\times K\text{-WAY discriminator},\quad K=2}.
\]

## 4.2 Fixed Soft

固定第一阶段中心：

\[
c_0^{(0)},c_1^{(0)}.
\]

计算：

\[
d_{ik}=\|z_i-c_k^{(0)}\|_2^2
\]

再计算：

\[
p_{ik}
=
\frac{\exp(-d_{ik}/\tau_0)}
{\sum_j\exp(-d_{ij}/\tau_0)}.
\]

得到：

\[
p_i=[p_{i0},p_{i1}].
\]

## 4.3 Soft K-WAY Domain Loss

K-WAY discriminator 输出：

\[
q_i=[q_{i0},q_{i1}].
\]

Hard 版本：

\[
L_{dom}^{hard}
=
-\frac1B\sum_i\log q_{i,\hat d_i}.
\]

Soft 版本：

\[
\boxed{
L_{dom}^{soft}
=
-\frac1B
\sum_i\sum_{k=1}^{K}
p_{ik}\log q_{ik}
}
\]

也就是用 soft latent-domain membership 作为 K-WAY discriminator 的 target distribution。

## 4.4 GRL 保持不变

\[
GRL(f)=f
\]

forward 不改变：

\[
\frac{\partial GRL}{\partial f}=-\lambda I.
\]

因此：

- discriminator 尽力识别潜在域；
- Student 通过反向域梯度抑制 feat3 中可用于潜在域区分的信息；
- Detection + FAB/Triplet 保持病害检测与特征判别能力。

Soft Assignment 只是改变 discriminator 的监督形式，不改变对抗机制。

## 4.5 Soft Assignment 必须 detach

\[
p_i=detach(p_i)
\]

cluster centers 也：

\[
c_k=detach(c_k).
\]

即聚类模块只产生 domain target，不参与 detection network 的可微反向传播。

---

# 5. Online Latent-Domain Clustering

## 5.1 Online 不重新寻找 K

第一阶段已经确定：

\[
\boxed{K=2}.
\]

Online 只更新：

\[
c_0,c_1
\]

及相应 assignment。

禁止在线阶段重新搜索 K。

## 5.2 只使用 Source Training Set

Online clustering 只能使用：

\[
\boxed{\text{source training images}}
\]

不得使用：

- source validation；
- target validation；
- target test；
- 任何 target statistics。

## 5.3 Online Style Feature

每次更新时：

1. `eval/inference mode`；
2. `torch.no_grad()`；
3. 当前 Student；
4. 全部 source training images；
5. deterministic preprocessing；
6. feat1；
7. channel-wise μ/σ；
8. 拼成 256-D style feature；
9. 使用 Stage-1 scaler 转换。

即：

\[
z_i^{(t)}
=
Scaler_0(
[\mu(feat1_i^{(t)}),\sigma(feat1_i^{(t)})]
).
\]

## 5.4 Clustering pass 必须关闭随机增强

在线更新的目的是测量 representation drift。

因此 clustering pass 必须关闭：

- Mosaic；
- MixUp；
- random HSV；
- random flip；
- 其他会改变图像 style 的随机增强。

只保留 deterministic resize / letterbox / normalization。

否则 cluster 变化可能来自 augmentation noise，而不是 Student representation drift。

## 5.5 StandardScaler 永远固定

第一阶段：

\[
Scaler_0.
\]

所有后续阶段：

\[
\boxed{
z^{(t)}=Scaler_0(style^{(t)})
}
\]

禁止：

\[
Scaler_t.fit(style^{(t)}).
\]

这样才能保证不同时间点处于同一坐标系，center movement 才能解释为 representation drift。

---

# 6. Online Hard

每次更新：

\[
z_i^{(t)}
\rightarrow
K\text{-Means}(K=2)
\rightarrow
\hat d_i^{(t)}.
\]

然后：

\[
L_{dom}^{hard}
=
-\frac1B
\sum_i
\log q_{i,\hat d_i^{(t)}}.
\]

其他训练设置完全不变。

---

# 7. Online Soft

每次更新：

\[
z_i^{(t)}
\rightarrow
c_k^{(t)}
\rightarrow
d_{ik}^{(t)}
\rightarrow
p_{ik}^{(t)}.
\]

采用：

\[
p_{ik}^{(t)}
=
\frac{
\exp(-d_{ik}^{(t)}/\tau_t)
}{
\sum_j\exp(-d_{ij}^{(t)}/\tau_t)
}.
\]

其中：

\[
\boxed{
\tau_t=
\operatorname{median}_i
|d_{i0}^{(t)}-d_{i1}^{(t)}|
}
\]

使 temperature 随当前 style-space distance scale 自适应。

然后使用：

\[
L_{dom}^{soft}
=
-\frac1B
\sum_i\sum_k
p_{ik}^{(t)}\log q_{ik}.
\]

---

# 8. Online Soft Center Update

对于 Soft + Online，使用 responsibility-weighted center：

\[
\boxed{
c_k^{(t+1)}
=
\frac{
\sum_i p_{ik}^{(t)}z_i^{(t)}
}{
\sum_i p_{ik}^{(t)}
}
}
\]

这是标准 Soft K-Means 的 weighted M-step。

第一版不加入 center EMA。

原因：当前实验只研究 Soft 和 Online 两个因素；再增加 EMA center 会引入第三个变量。

如果后续发现 center oscillation，再单独研究 EMA center，不能在本阶段自行加入。

---

# 9. Cluster Identity Alignment

K-Means 的 cluster index 没有固定语义。

例如：

```text
第10 epoch：
Cluster 0 = style-A
Cluster 1 = style-B

第15 epoch：
Cluster 0 = style-B
Cluster 1 = style-A
```

因此必须在每次 Online update 后进行 identity alignment。

## K=2 实现

只比较：

\[
0\rightarrow0,\;1\rightarrow1
\]

和：

\[
0\rightarrow1,\;1\rightarrow0.
\]

选择与上一轮 assignment 最大一致的 permutation。

对未来 K>2 的扩展，可使用 Hungarian / Kuhn-Munkres algorithm。

MMLD 明确采用 Kuhn-Munkres 对重新聚类后的 pseudo-domain labels 进行 permutation alignment，因此这一处理具有直接文献依据。

---

# 10. Online Update Schedule

推荐主实验：

\[
\boxed{Warmup=10\ epochs}
\]

之后：

\[
\boxed{每5个epoch更新一次}.
\]

即：

```text
Epoch 0–9     使用 Stage-1 centers
Epoch 10      Online update
Epoch 10–14   使用新 centers / targets
Epoch 15      Online update
Epoch 15–19   使用新 centers / targets
...
```

MMLD 原始方法每 epoch 重新聚类；本项目采用 5 epoch 间隔是检测任务中的计算成本折中。每次更新需要对全部 source images 做 feat1 forward，因此没必要每个 iteration 更新。

如果资源允许，可额外做 `interval=1` 的敏感性实验，但不是第一批主实验。

---

# 11. 不加入 EMA Teacher

当前正式实验：

\[
\boxed{\text{Online clustering directly uses current Student feat1}}
\]

暂时不加入 EMA Teacher。

原因：

- 需要保持 2×2 消融清晰；
- MMLD 已经提供直接在线重聚类依据；
- Teacher 会成为额外变量；
- 目前没有证据证明必须使用 Teacher。

如果后续发现 center / assignment 剧烈震荡，再将 EMA Teacher 作为独立后续实验。

---

# 12. 四组正式消融实验

本阶段一次性实现以下 2×2 matrix：

| 实验 | Assignment | Center update | K-WAY | 目的 |
|---|---|---|---|---|
| A | Hard | Fixed | K=2 | 当前 Latent Hard K-WAY baseline |
| B | Soft | Fixed | K=2 | 验证 Soft Assignment |
| C | Hard | Online | K=2 | 验证 Online Clustering |
| D | Soft | Online | K=2 | **最终完整候选** |

即：

\[
A=Hard+Fixed
\]

\[
B=Soft+Fixed
\]

\[
C=Hard+Online
\]

\[
D=Soft+Online.
\]

**虽然四组一次性实现，但 A 必须先作为 regression check 跑通，确认新代码没有改变现有 baseline 后，再运行 B/C/D。**

---

# 13. 2×2 消融如何解释

## 13.1 Soft 独立贡献

\[
\Delta_{Soft}=B-A.
\]

回答：

> 固定潜在域中心时，仅把 hard target 改成 soft target 是否有效？

## 13.2 Online 独立贡献

\[
\Delta_{Online}=C-A.
\]

回答：

> 保持 Hard Assignment 不变时，仅更新 latent-domain centers 是否有效？

## 13.3 联合贡献

\[
\Delta_{Joint}=D-A.
\]

回答：

> Soft + Online 相对于当前 baseline 的整体收益。

## 13.4 交互趋势

可以计算：

\[
I=(D-C)-(B-A).
\]

如果 \(I>0\)，说明 Soft 在 Online 条件下的额外收益高于 Fixed 条件下的收益，存在正向交互趋势。

正式论文中只有在进一步进行适当统计检验后，才能使用“interaction effect / 协同作用”这类强表述；普通实验结果只描述为“联合收益”。

---

# 14. 统一训练目标

四组实验统一：

\[
L_{total}
=
L_{det}
+
\lambda_{FAB}L_{FAB}
+
\lambda_{adv}L_{domain}.
\]

A/C：

\[
L_{domain}=L_{domain}^{hard}.
\]

B/D：

\[
L_{domain}=L_{domain}^{soft}.
\]

除 assignment 与 center update 外，所有 loss weight 保持 Stage-2 完全一致。

---

# 15. 数据与训练公平性

四组必须严格保持：

- 相同 source/target split；
- 相同 training set；
- 相同 validation set；
- 相同 detector；
- 相同 image size；
- 相同 batch size；
- 相同 optimizer；
- 相同 learning rate；
- 相同 epoch；
- 相同 data augmentation；
- 相同 checkpoint selection；
- 相同 evaluation code。

Target domain 只在最终 evaluation 使用。

不得根据 target mAP：

- 选择 temperature；
- 选择 online interval；
- 选择 checkpoint；
- 选择 center update 方法。

---

# 16. Seed 设计

第一轮代码验证：

\[
seed=42.
\]

四组全部跑通后，正式实验建议：

\[
seed\in\{11,42,3407\}.
\]

四组使用完全相同的 seed 集合，最终报告：

\[
mean\pm std.
\]

如果计算资源有限，可以先用单 seed 做代码/方向筛选，但论文最终表格应使用统一多 seed 结果。

---

# 17. Code Architecture

不得复制四套训练代码。

建议新增独立模块：

```text
latent_domain/
├── style_feature.py
├── clustering.py
├── soft_assignment.py
├── online_cluster.py
├── cluster_alignment.py
├── domain_target_cache.py
└── diagnostics.py
```

训练配置统一：

```yaml
latent_domain:
  enabled: true
  K: 2

  assignment:
    mode: hard          # hard / soft

  center_update:
    mode: fixed         # fixed / online

  style:
    layer: feat1
    statistic: [mean, std]
    dim: 256

  scaler:
    mode: fixed_stage1

  soft:
    temperature: source_median_delta
    detach_target: true

  online:
    warmup_epochs: 10
    update_interval: 5
    clustering: kmeans
    alignment: true
    use_target: false
```

四组仅切换：

```text
A:
assignment=hard
center_update=fixed

B:
assignment=soft
center_update=fixed

C:
assignment=hard
center_update=online

D:
assignment=soft
center_update=online
```

---

# 18. Domain Target Cache

Online update 后，为每个 source image 保存：

Hard：

```text
image_id → 0 / 1
```

Soft：

```text
image_id → [p0, p1]
```

训练 dataloader 根据 `image_id` 读取对应 target。

这样避免每个 mini-batch 重复计算 style feature。

每次 Online update 后刷新 cache。

---

# 19. 最终完整 Online Soft 流程

```text
Stage 1:
固定 K=2
固定 StandardScaler
得到 c0,c1

        ↓

Epoch 0–9
当前 centers
        ↓
Soft assignment
        ↓
K-WAY target
        ↓
Student + GRL + Detection + FAB

        ↓

Epoch 10
关闭梯度
全部 source images
        ↓
当前 Student feat1
        ↓
μ / σ
        ↓
256-D style feature
        ↓
固定 Stage-1 scaler
        ↓
当前 centers 下计算 distances
        ↓
Soft assignment
        ↓
Soft weighted center update
        ↓
Cluster ID alignment
        ↓
刷新 domain-target cache

        ↓

Epoch 10–14
继续正常训练

        ↓

Epoch 15
再次 Online update

        ↓

...

        ↓

训练结束
        ↓
Source validation 选择 checkpoint
        ↓
Unseen target evaluation
```

---

# 20. 推荐论文结果表

## 主消融表

| Method | Assignment | Center | Avg mAP@0.5 | NO | CZ | China-D | China-M |
|---|---|---|---:|---:|---:|---:|---:|
| Latent K-WAY | Hard | Fixed | ... | ... | ... | ... | ... |
| + Soft | Soft | Fixed | ... | ... | ... | ... | ... |
| + Online | Hard | Online | ... | ... | ... | ... | ... |
| **Ours** | **Soft** | **Online** | **...** | **...** | **...** | **...** | **...** |

第二张表：

| Component | Improvement |
|---|---:|
| Soft Assignment | \(B-A\) |
| Online Clustering | \(C-A\) |
| Soft + Online | \(D-A\) |

---

# 21. 建议的解释性分析

## 21.1 Hard vs Soft

展示：

- \(\Delta\) 分布；
- \(p_{max}\) 分布；
- entropy 分布。

核心解释：

> Hard assignment 将边界样本强制映射到单一潜在域；Soft assignment 保留其潜在域归属的不确定性。

## 21.2 Online Center Movement

记录：

\[
\|c_k^{(t+1)}-c_k^{(t)}\|_2.
\]

并用 PCA 将 256-D centers 投影到二维，仅用于可视化。

如果 center movement 很小：

> Fixed center 已经较稳定。

如果持续移动：

> 表明 Student representation 存在 latent-style drift，为 Online 更新提供直接证据。

## 21.3 Assignment Stability

每次 update 计算：

\[
r^{(t)}
=
\frac1N
\sum_i
\mathbf{1}
[
\hat d_i^{(t)}
\neq
\hat d_i^{(t-1)}
].
\]

Soft 情况还可报告：

\[
\frac1N\sum_i
\|p_i^{(t)}-p_i^{(t-1)}\|_1.
\]

用于判断 Online 更新是否过于激进。

---

# 22. 失败情况如何处理

## 情况 A：Soft ≈ Hard

说明当前潜在域边界已经很清晰，Soft 信息可能没有明显增益。

## 情况 B：Online ≈ Fixed

说明 Student 训练期间 style feature 漂移有限，固定 centers 已经足够。

## 情况 C：Online 下降

先检查：

- center movement；
- assignment change ratio；
- cluster size；
- ID alignment；
- update interval；
- clustering pass 是否真的关闭随机增强；
- scaler 是否被错误重新 fit。

不能直接修改研究主线。

## 情况 D：Soft + Online 最好

如果：

\[
D>A,\quad D>B,\quad D>C
\]

且多 seed 结果稳定，则可以把 Online Soft K-WAY 作为最终方法。

---

# 23. 与已有研究的关系

## 23.1 MMLD

Matsuura & Harada, AAAI 2020：

*Domain Generalization Using a Mixture of Multiple Latent Domains*

支持：

- latent domain 可以存在于混合 source data；
- 低层 convolutional feature statistics 的 mean/std 可以作为 style/domain-discriminative features；
- clustering 可以产生 pseudo-domain labels；
- pseudo-domain labels 可以用于 adversarial learning；
- 训练过程中可以迭代重新聚类；
- 需要处理 cluster-ID permutation。

Paper：
https://ojs.aaai.org/index.php/AAAI/article/view/6846

PDF：
https://ojs.aaai.org/index.php/AAAI/article/download/6846/6700

Code：
https://github.com/mil-tokyo/dg_mmld

## 23.2 DANN / GRL

Ganin et al., JMLR 2016：

*Domain-Adversarial Training of Neural Networks*

支持 GRL 对抗机制：

\[
GRL(f)=f,\qquad
\frac{\partial GRL}{\partial f}=-\lambda I.
\]

Paper：
https://www.jmlr.org/papers/v17/15-239.html

## 23.3 Soft K-Means

Soft K-Means 使用：

\[
p_{ik}=softmax(-d_{ik}/\tau)
\]

并通过 responsibility 对 cluster center 加权更新：

\[
c_k=
\frac{\sum_i p_{ik}z_i}{\sum_i p_{ik}}.
\]

参考：
https://www.teach.cs.toronto.edu/~csc311notes/unsupervised/kmeans.html

## 23.4 COMEN

Chen et al., CVPR 2022：

*Compound Domain Generalization via Meta-Knowledge Encoding*

该工作讨论 compound source domains 和 latent-domain assignment，并采用 temperature 控制的概率式 assignment，可作为 Soft Latent-Domain Assignment 的相关研究依据。

PDF：
https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_Compound_Domain_Generalization_via_Meta-Knowledge_Encoding_CVPR_2022_paper.pdf

**注意：COMEN 并没有提出本项目的 Soft K-WAY adversarial discriminator。因此只能作为相关研究依据，不能表述为“本方法直接采用 COMEN”。**

---

# 24. 本阶段的创新边界

目前不要把以下内容提前写成已经被证明的创新：

- “Soft K-WAY 已经优于 Hard K-WAY”；
- “Online Clustering 一定有效”；
- “Soft + Online 一定存在协同作用”；
- “两个潜在域就是现实中的两个真实 domain”。

这些都需要实验支持。

本阶段真正要验证的是：

\[
\boxed{
Hard+Fixed
\rightarrow
Soft+Fixed
}
\]

和：

\[
\boxed{
Hard+Fixed
\rightarrow
Hard+Online
}
\]

以及：

\[
\boxed{
Hard+Fixed
\rightarrow
Soft+Online
}
\]

如果结果成立，再将最终方法概括为：

> **基于稳定潜在域发现的 Soft-Online K-WAY Domain Adversarial Learning。**

---

# 25. Codex 执行顺序

虽然两个新组件必须一次性实现，但实际运行按照：

### Step 0：先验诊断

完成：

\[
\Delta
\rightarrow
p_{max}
\rightarrow
Entropy.
\]

不重新训练。

### Step 1：统一实现

一次性实现：

```text
Hard / Soft
+
Fixed / Online
```

### Step 2：A 回归测试

运行：

\[
Hard+Fixed.
\]

确认结果与当前 Stage-2 Latent Hard K-WAY baseline 一致。

**A 不通过，停止，不进入 B/C/D。**

### Step 3：正式运行 B/C/D

```text
B = Soft + Fixed
C = Hard + Online
D = Soft + Online
```

统一 seed、训练协议和 evaluation。

---

# 26. 明确禁止

Codex 本阶段不得：

1. 修改 \(K=2\)；
2. 恢复多 Expert；
3. 增加多个 discriminator；
4. 修改 detector；
5. 修改 FAB/Triplet 定义；
6. 改变已有 loss weight；
7. 使用 target data 做 clustering；
8. 使用 target mAP 选择 temperature；
9. 每次 Online update 重新 fit StandardScaler；
10. clustering pass 使用随机增强；
11. 让 clustering 进入反向传播；
12. 擅自加入 EMA Teacher；
13. 擅自加入 SupCon；
14. 擅自换成 GMM、DBSCAN 等新的 clustering algorithm；
15. 因某组结果不好而改变实验主线。

如果发现实现问题，先修正实现；如果发现方法效果不好，记录结果并分析原因，不允许擅自改变研究问题。

---

# 27. 最终论文故事

如果实验结果支持，论文逻辑可以自然形成：

> 原始 MAMDG 以国家标签作为 domain supervision，但国家标签未必对应真正决定视觉分布差异的潜在域。首先，从 Student 低层特征的通道均值与标准差构造 style representation，通过无监督聚类发现两个稳定潜在域。在此基础上，以单一 K-WAY domain discriminator 替代原多专家、多判别器结构，验证潜在域能够直接用于 domain-adversarial representation learning。进一步考虑到 hard pseudo-domain assignment 会将处于潜在域边界的样本强制归入单一域，而 Student 持续训练又可能导致潜在域中心与当前表示空间发生偏移，因此分别引入 Soft Latent-Domain Assignment 与 Online Latent-Domain Updating，并通过 2×2 消融实验验证两种机制的独立贡献和联合效果。

**注意：上述是实验假设对应的论文逻辑，不是预先写死的实验结论。最终以 A/B/C/D 的实际结果为准。**
