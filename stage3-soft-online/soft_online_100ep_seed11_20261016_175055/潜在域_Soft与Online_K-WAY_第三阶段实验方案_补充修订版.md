# 潜在域 Soft Assignment + Online K-WAY 第三阶段实验方案补充修订版

> **用途：交由 Codex 执行第三阶段实验。**
>
> 本文是在前一版“Soft + Online 同时实现、2×2 消融”方案基础上的正式修订。核心研究主线不改变，但对温度诊断、Online 更新循环、Soft 的定义、FAB Triplet 标签、评价指标口径以及实现边界作进一步明确。
>
> **最终主线：**
>
> \[
> \boxed{
> \text{潜在域发现}
> \rightarrow
> \text{Hard K-WAY}
> \rightarrow
> \text{Soft Latent-Domain Assignment}
> +
> \text{Online Re-clustering}
> }
> \]
>
> **本阶段不加入 EMA Teacher，不加入 Soft K-Means 的软中心更新，不在线更新 FAB Triplet 的域分组。**

---

# 一、第三阶段研究目标

当前已经完成两个阶段：

## 第一阶段：潜在域发现

基于原始三个国家源域的训练图像，从 Student 的浅层特征中提取风格统计：

\[
z_i=
[
\mu(feat1_i),
\sigma(feat1_i)
]
\in\mathbb{R}^{256}
\]

经第一阶段确定的 `StandardScaler` 标准化后，对全部 source training images 进行聚类。

当前已经确定：

\[
\boxed{K=2}
\]

并且重采样聚类稳定性已经达到：

\[
ARI=0.9915\pm0.0031
\]

因此本阶段**不再重新搜索潜在域数量 K**。

---

## 第二阶段：单 K-WAY 域对抗

将原 MAMDG 中“多专家 + 多判别器”的国家域对抗结构改为：

\[
\boxed{\text{Single K-WAY Domain Discriminator}}
\]

当前：

\[
K=2
\]

采用：

\[
feat3
\rightarrow
GRL
\rightarrow
D_{K-way}
\]

并与原有 Detection Loss 和 FAB Triplet Loss 联合训练。

第二阶段的核心结论是：

> 已经证明由潜在域替代原始国家域，并采用单一 K-WAY 判别器进行域对抗学习，在当前任务中具有可行性。

---

# 二、本阶段真正要研究的问题

第三阶段不再研究：

> “有没有潜在域？”

也不再研究：

> “K 应该取多少？”

而是进一步研究两个问题。

## 问题 1：Hard Assignment 是否过于离散？

当前每张图片只有一个：

\[
y_i\in\{0,1\}
\]

例如：

\[
y_i=[1,0]
\]

但如果某张图片在两个潜在域中心之间距离非常接近，那么强行指定一个域可能过于粗糙。

因此研究：

\[
\boxed{
Hard\ Assignment
\rightarrow
Soft\ Latent-Domain\ Assignment
}
\]

---

## 问题 2：潜在域中心是否应该固定？

Student 在训练过程中不断更新：

\[
\theta_0
\rightarrow
\theta_1
\rightarrow
\theta_2
\rightarrow\cdots
\]

因此用于潜在域发现的 `feat1` 也会发生变化：

\[
z_i^{(0)}
\rightarrow
z_i^{(1)}
\rightarrow
z_i^{(2)}
\rightarrow\cdots
\]

第一阶段得到的固定 cluster centers：

\[
c_0^{(0)},c_1^{(0)}
\]

未必始终适合后续 Student 的特征空间。

因此研究：

\[
\boxed{
Fixed\ Latent\ Domains
\rightarrow
Online\ Latent\ Domain\ Re-clustering
}
\]

---

# 三、重要概念修正：本阶段的 Soft 不是 Soft K-Means

这是本次修订最重要的改变之一。

## 3.1 不采用“Soft K-Means Center Update”作为主实验

标准 Soft K-Means 可以利用 soft responsibility：

\[
p_{ik}
=
\frac{
\exp(-d_{ik}/\tau)
}{
\sum_j\exp(-d_{ij}/\tau)
}
\]

并进一步采用：

\[
c_k=
\frac{
\sum_i p_{ik}z_i
}{
\sum_i p_{ik}
}
\]

进行软加权中心更新。

**本阶段主实验不采用这一机制。**

原因：

如果 Hard + Online 使用普通 K-Means，而 Soft + Online 同时使用 Soft K-Means，那么：

\[
D-C
\]

同时改变：

1. 域监督标签；
2. cluster center 的估计方式。

此时无法将性能变化明确归因于 Soft Assignment。

---

## 3.2 本阶段 Soft 的正式定义

本阶段将 Soft 定义为：

\[
\boxed{
\text{Soft Latent-Domain Assignment}
}
\]

即：

> **cluster centers 仍然由普通 K-Means 得到，Soft 仅负责把样本到各 cluster center 的距离转换为连续的 latent-domain assignment。**

因此：

\[
\boxed{
K\text{-Means Centers}
+
\text{Soft Assignment}
}
\]

才是本阶段的正式方案。

---

# 四、Soft Assignment 的计算

对于样本 \(x_i\)，首先得到：

\[
z_i=
[
\mu(feat1_i),
\sigma(feat1_i)
]
\]

经过固定的 Stage-1 StandardScaler 后，得到标准化风格特征。

对于两个潜在域中心：

\[
c_0,c_1
\]

计算：

\[
d_{i0}=\|z_i-c_0\|_2^2
\]

\[
d_{i1}=\|z_i-c_1\|_2^2
\]

然后：

\[
p_{ik}
=
\frac{
\exp(-d_{ik}/\tau)
}{
\sum_{j=0}^{1}
\exp(-d_{ij}/\tau)
}
\]

因此：

\[
p_i=[p_{i0},p_{i1}]
\]

满足：

\[
p_{i0}+p_{i1}=1
\]

例如：

\[
[0.98,0.02]
\]

表示样本高度偏向潜在域 0；

\[
[0.72,0.28]
\]

表示样本明显偏向潜在域 0，但仍具有一定潜在域 1 的归属；

\[
[0.51,0.49]
\]

表示样本接近两个潜在域之间的边界。

### 注意

论文中不要把 \(p_{ik}\) 直接表述为经过校准的“真实概率”。

更严谨的术语是：

> **soft assignment / responsibility / latent-domain membership weight**

即“基于距离得到的潜在域软归属权重”。

---

# 五、正式训练前的先验诊断

这一步不重新训练模型，直接利用第一阶段已经保存的数据完成。

已有：

- Stage-1 StandardScaler；
- \(K=2\) cluster centers；
- 每张 source training image 的 256 维 style feature。

---

## 5.1 原始距离

计算：

\[
d_{i0},d_{i1}
\]

---

## 5.2 Absolute Distance Margin

计算：

\[
\boxed{
\Delta_i=
|d_{i0}-d_{i1}|
}
\]

其含义：

- \(\Delta_i\) 大：样本明显更接近某一个潜在域；
- \(\Delta_i\) 小：样本更接近潜在域边界。

---

## 5.3 Relative Margin

为了避免绝对距离尺度对解释产生影响，同时计算：

\[
\boxed{
\gamma_i=
\frac{
d_{i,(2)}-d_{i,(1)}
}{
d_{i,(2)}+d_{i,(1)}+\epsilon
}
}
\]

其中：

- \(d_{i,(1)}\)：最近 cluster center 的距离；
- \(d_{i,(2)}\)：第二近 cluster center 的距离。

\[
\gamma_i\rightarrow0
\]

表示两个潜在域的相对距离接近；

\[
\gamma_i\rightarrow1
\]

表示某一潜在域明显更近。

---

# 六、Temperature 诊断必须避免循环论证

对于 \(K=2\)：

\[
p_{\max}
=
\max(p_{i0},p_{i1})
=
\sigma\left(
\frac{\Delta_i}{\tau}
\right)
\]

因此 temperature 会主动控制 soft assignment 的尖锐程度。

例如，如果机械地设置：

\[
\tau_0=\operatorname{median}(\Delta)
\]

那么处于中位数 margin 的样本必然具有：

\[
p_{\max}\approx\sigma(1)\approx0.731
\]

因此：

> **不能仅凭 \(\tau_0\) 下的 \(p_{\max}\) 分布证明数据天然存在大量模糊样本。**

---

## 6.1 诊断第一层：完全不依赖 temperature

必须首先报告：

- \(d_{i0},d_{i1}\) 的分布；
- \(\Delta_i\) 分布；
- \(\gamma_i\) 分布；
- \(\Delta\) 的分位数；
- \(\gamma\) 的分位数。

这一部分用于回答：

> **样本在原始潜在域空间中是否天然存在大量接近 cluster boundary 的样本？**

---

## 6.2 诊断第二层：Temperature Sensitivity

再定义：

\[
\tau=\alpha\cdot
\operatorname{median}(\Delta)
\]

测试：

\[
\boxed{
\alpha\in\{0.25,0.5,1,2\}
}
\]

并报告：

- \(p_{\max}\) 分布；
- assignment entropy：

\[
H_i=
-\sum_{k=0}^{1}
p_{ik}\log p_{ik}
\]

- 各置信度区间样本比例。

其中：

\[
p_{\max}\rightarrow1
\]

表示 assignment 更尖锐；

\[
p_{\max}\rightarrow0.5
\]

表示 assignment 更平滑。

---

## 6.3 诊断输出

Codex 至少输出：

| 指标 | 结果 |
|---|---:|
| Cluster 0 样本数 | |
| Cluster 1 样本数 | |
| \(\Delta\) 中位数 | |
| \(\Delta\) P25/P75/P90 | |
| \(\gamma\) 中位数 | |
| \(\gamma\) P25/P75/P90 | |
| 平均 entropy | |
| 各 \(\alpha\) 下 \(p_{\max}\) 分布 | |

以及：

1. \(\Delta\) histogram；
2. \(\gamma\) histogram；
3. 不同 temperature 的 \(p_{\max}\) 分布；
4. entropy 分布。

### 重要

该诊断**不决定是否执行 Soft 实验**。

无论诊断结果如何，都执行 Soft + Fixed 和 Soft + Online 两组实验。

诊断的作用是：

> 为论文解释 Soft Assignment 的必要性提供数据依据。

---

# 七、Temperature 的正式实验规则

诊断 temperature 与正式训练 temperature 必须区分。

## 7.1 第一版正式实验

建议首先使用：

\[
\boxed{
\tau=
0.5\times
\operatorname{median}
(\Delta^{Stage1})
}
\]

作为默认 temperature。

原因：

- 不直接采用 \(\tau=\operatorname{median}(\Delta)\)，避免 assignment 被人为压到较软的中间状态；
- \(\alpha=0.5\) 是诊断中的一个明确、可复现候选；
- 不依赖目标域测试结果；
- 不改变 K、cluster centers 或其他模型组件。

对于中位数 margin：

\[
p_{\max}=\sigma(2)\approx0.881
\]

因此默认 assignment 会保持一定的确定性，同时允许边界样本保留软归属。

---

## 7.2 Temperature 必须固定

正式训练开始后：

\[
\boxed{\tau=\text{constant}}
\]

不能在 Online Refresh 时重新计算：

\[
\tau_t=
0.5\times
\operatorname{median}(\Delta_t)
\]

否则 Online 阶段同时改变：

- cluster centers；
- assignment；
- temperature。

会破坏消融解释。

---

## 7.3 若需要调整 temperature

只允许基于 **source-only 诊断** 调整。

原则：

> 先完成 \(\alpha\) 敏感性分析，再确定正式 temperature；不得使用任何 unseen target domain 的结果选择 temperature。

如果默认 \(\alpha=0.5\) 在训练过程中出现明显的数值或优化问题，再从：

\[
\alpha\in\{0.25,0.5,1,2\}
\]

中进行 source-only 预先确定。

---

# 八、Online Clustering 的正式实现

## 8.1 不使用 EMA Teacher

本阶段正式方案：

\[
\boxed{
Student-only\ Online\ Clustering
}
\]

即：

\[
Student_t
\rightarrow
feat1
\rightarrow
style\ feature
\rightarrow
K=2\ K\text{-Means}
\]

不增加 EMA Teacher。

原因：

1. Online Clustering 本身不要求 Teacher；
2. 现有 MMLD 已经采用当前 feature extractor 迭代提取低层风格特征、重新聚类和更新 pseudo-domain labels；
3. 增加 Teacher 会引入额外模型和 EMA decay 超参数；
4. 会使最终性能变化无法清晰归因于 Online Clustering。

---

# 九、Online Refresh 的具体流程

设当前训练 epoch 为 \(t\)。

建议第一版：

\[
\boxed{
Warmup=10\ epochs
}
\]

之后：

\[
\boxed{
Update\ Interval=5\ epochs
}
\]

即：

\[
t=10,15,20,25,\ldots
\]

进行 latent-domain refresh。

---

## 9.1 Refresh Step 1：暂停训练梯度

执行：

```python
model.eval()
with torch.no_grad():
    ...
```

此阶段：

- 不计算 gradient；
- 不更新 Student；
- 不更新 optimizer。

---

## 9.2 Refresh Step 2：使用完整 Source Training Set

必须使用：

\[
\boxed{\text{Source Training Set only}}
\]

包括原始三个 source domains 的训练图片。

禁止使用：

- Norway；
- Czech；
- China-D；
- China-M。

禁止使用任何 unseen target information 进行：

- clustering；
- temperature selection；
- center selection；
- hyperparameter selection。

---

## 9.3 Refresh Step 3：关闭随机增强

重新提取 style feature 时：

\[
\boxed{\text{Disable random data augmentation}}
\]

禁止：

- Mosaic；
- MixUp；
- Random Crop；
- Random Flip；
- Color Jitter；
- 其他会改变图像风格统计的随机增强。

原因：

> Online Clustering 的目标是跟踪 Student feature representation 的变化，而不是跟踪随机数据增强造成的 style feature 波动。

---

## 9.4 Refresh Step 4：提取 feat1

对于全部 source training images：

\[
x_i
\rightarrow
Student_t
\rightarrow
feat1_i^{(t)}
\]

计算：

\[
\mu_i^{(t)}
\]

\[
\sigma_i^{(t)}
\]

得到：

\[
z_i^{(t)}
=
[
\mu_i^{(t)},
\sigma_i^{(t)}
]
\]

仍然保持：

\[
z_i^{(t)}\in\mathbb{R}^{256}
\]

---

# 十、StandardScaler 必须固定

这是实现中的强制要求。

第一阶段已经拟合：

\[
Scaler_0
\]

因此：

\[
\boxed{
z_i^{(t)}
\rightarrow
Scaler_0.transform
\rightarrow
\tilde z_i^{(t)}
}
\]

始终使用第一阶段的 scaler。

禁止：

```python
scaler.fit(current_style_features)
```

或者：

```python
scaler_t = StandardScaler()
scaler_t.fit(...)
```

Online 阶段只允许：

```python
scaler.transform(...)
```

原因：

> 如果每次 Online Refresh 都重新拟合 StandardScaler，就同时改变了特征坐标系，无法区分 cluster center 的变化究竟来自 Student feature drift，还是来自重新标准化。

---

# 十一、Online Refresh 使用普通 K-Means

每次 refresh：

\[
\boxed{K=2}
\]

保持不变。

使用当前 Student 的 style features：

\[
\tilde z_i^{(t)}
\]

执行普通 K-Means：

\[
K=2
\]

得到：

\[
\tilde c_0^{(t)},\tilde c_1^{(t)}
\]

K-Means 内部允许自身进行多轮迭代直到收敛。

这里的“Online”指：

> **在模型训练过程中周期性重新进行一次 K=2 聚类。**

并不意味着：

> 每个 minibatch 做一次 K-Means。

---

# 十二、Cluster ID Alignment

重新 K-Means 后必须解决 cluster label permutation。

例如：

上一轮：

```text
Cluster 0 = style A
Cluster 1 = style B
```

下一轮可能：

```text
Cluster 0 = style B
Cluster 1 = style A
```

虽然聚类结构没有变化，但 K-WAY 的标签会完全翻转。

---

## 12.1 K=2 的实现

比较两个可能的映射：

### Mapping A

\[
0\rightarrow0,\quad1\rightarrow1
\]

### Mapping B

\[
0\rightarrow1,\quad1\rightarrow0
\]

计算新旧 assignment 的一致程度，选择一致程度更高的 mapping。

完成后得到：

\[
c_0^{(t)},c_1^{(t)}
\]

其中 cluster identity 与上一轮保持一致。

---

## 12.2 第一轮 Online Refresh

第一次 refresh 使用 Stage-2 的 cluster identity 作为 reference。

之后每一次：

\[
t
\rightarrow
t+1
\]

均与上一轮 aligned centers / assignments 对齐。

---

# 十三、更新中心以后必须重新计算距离和 Assignment

这是本次修订中必须明确的实现要求。

不能：

```text
重新聚类
↓
更新 center
↓
继续使用旧的 distance / old membership
```

正确流程：

\[
\boxed{
\text{New K-Means}
\rightarrow
\text{ID Alignment}
\rightarrow
\text{New Centers}
\rightarrow
\text{Recompute Distances}
\rightarrow
\text{Recompute Assignment}
}
\]

即：

\[
d_{ik}^{(t)}
=
\|
\tilde z_i^{(t)}
-
c_k^{(t)}
\|_2^2
\]

---

## 13.1 Hard Assignment

\[
y_i^{(t)}
=
\arg\min_k d_{ik}^{(t)}
\]

得到：

\[
y_i^{(t)}\in\{0,1\}
\]

---

## 13.2 Soft Assignment

使用固定：

\[
\tau
\]

计算：

\[
p_{ik}^{(t)}
=
\frac{
\exp(-d_{ik}^{(t)}/\tau)
}{
\sum_j
\exp(-d_{ij}^{(t)}/\tau)
}
\]

因此：

> **缓存的 assignment 必须明确对应当前这一版 center。**

---

# 十四、Soft Assignment 不参与聚类中心更新

Soft 实验中：

\[
p_i
\]

只用于：

\[
K-WAY\ Domain\ Discriminator
\]

不用于：

\[
c_k
\]

的计算。

因此：

\[
\boxed{
c_k
\text{ 始终由普通 K-Means 得到}
}
\]

这保证：

### C：Hard + Online

和

### D：Soft + Online

使用：

\[
\boxed{\text{完全相同的 Online cluster centers}}
\]

两者唯一变化：

\[
\boxed{
Hard\ Target
\leftrightarrow
Soft\ Target
}
\]

因此：

\[
D-C
\]

可以真正解释为：

> Soft Latent-Domain Assignment 在 Online 潜在域结构下带来的增益。

---

# 十五、K-WAY Domain Loss

K-WAY discriminator：

\[
D_{K-way}(GRL(feat3))
\]

输出：

\[
q_i=
[q_{i0},q_{i1}]
\]

---

## 15.1 Hard

当前 Stage-2 / Hard Online：

\[
L_{dom}^{hard}
=
-\frac1B
\sum_i
\log q_{i,y_i}
\]

---

## 15.2 Soft

Soft Assignment：

\[
p_i=[p_{i0},p_{i1}]
\]

使用：

\[
\boxed{
L_{dom}^{soft}
=
-\frac1B
\sum_i
\sum_{k=0}^{1}
p_{ik}\log q_{ik}
}
\]

Soft target 只改变 K-WAY domain supervision。

---

# 十六、聚类模块与反向传播必须解耦

K-Means、distance calculation、assignment calculation 都不能进入 detector 的反向传播图。

实现上：

```python
with torch.no_grad():
    ...
```

或者明确：

```python
style_features = style_features.detach()
centers = centers.detach()
assignments = assignments.detach()
```

保证：

\[
\boxed{
\text{Clustering does not backpropagate into Student}
}
\]

Student 只通过：

\[
L_{det}
+
L_{FAB}
+
\lambda_{adv}L_{dom}
\]

正常训练。

---

# 十七、FAB Triplet 的域分组必须固定

这是本阶段另一个强制要求。

MAMDG 的 FAB Triplet 中，域关系参与 positive / negative sample mining。

因此如果 Online 新域标签同时用于 FAB Triplet：

\[
Online\ Clustering
\rightarrow
Domain\ Label
\rightarrow
Triplet\ Mining
\rightarrow
FAB
\rightarrow
Student
\]

那么 Online 同时改变：

1. K-WAY domain supervision；
2. FAB Triplet sample mining。

最终无法判断性能变化来自哪一个机制。

---

## 17.1 正式规定

建立两个独立的 domain assignment：

### `adv_domain_assignment`

用于：

\[
\boxed{K-WAY\ Domain\ Discriminator}
\]

可以：

- Hard；
- Soft；
- Fixed；
- Online。

---

### `triplet_domain_assignment`

用于：

\[
\boxed{FAB\ Triplet}
\]

本阶段：

\[
\boxed{
\text{固定为 Stage-2 已确定的 domain grouping}
}
\]

不随 Online Clustering 更新。

---

## 17.2 数据流

```text
Latent Domain Discovery
          |
          +--------------------------+
          |                          |
          v                          v
adv_domain_assignment       triplet_domain_assignment
          |                          |
 Hard / Soft / Online             Fixed
          |                          |
          v                          v
     K-WAY D                     FAB Triplet
```

这样本阶段真正变化的只有：

\[
\boxed{\text{K-WAY adversarial supervision}}
\]

---

# 十八、最终 2×2 消融实验

这是本阶段核心实验矩阵。

| 实验 | Center | Assignment | Online | FAB Triplet |
|---|---|---|---|---|
| A | Stage-2 fixed K-Means | Hard | No | Fixed Stage-2 |
| B | Stage-2 fixed K-Means | Soft | No | Fixed Stage-2 |
| C | Online K-Means | Hard | Yes | Fixed Stage-2 |
| D | Online K-Means | Soft | Yes | Fixed Stage-2 |

---

## A：Hard + Fixed

即当前已经完成的 Stage-2：

\[
\boxed{
Hard+Fixed
}
\]

作为本阶段 baseline。

---

## B：Soft + Fixed

只改变：

\[
Hard\rightarrow Soft
\]

cluster centers 完全保持 A 不变。

回答：

> Soft Latent-Domain Assignment 是否有效？

---

## C：Hard + Online

只改变：

\[
Fixed\rightarrow Online
\]

assignment 仍然是：

\[
Hard
\]

回答：

> 潜在域中心是否需要随着 Student representation 动态更新？

---

## D：Soft + Online

同时具备：

\[
Soft
+
Online
\]

但：

> **D 与 C 使用完全相同的 Online K-Means center 更新机制。**

因此：

\[
D-C
\]

用于验证 Soft Assignment 在 Online setting 下是否仍然有效。

---

# 十九、2×2 消融的正式解释

四组实验需要围绕以下差分解释。

### Soft effect

\[
\boxed{
B-A
}
\]

Fixed center 条件下：

> Soft 相对于 Hard 的变化。

---

### Online effect

\[
\boxed{
C-A
}
\]

Hard assignment 条件下：

> Online 相对于 Fixed 的变化。

---

### Soft effect under Online

\[
\boxed{
D-C
}
\]

相同 Online centers 条件下：

> Soft 相对于 Hard 的变化。

---

### Online effect under Soft

\[
\boxed{
D-B
}
\]

相同 Soft assignment 条件下：

> Online 相对于 Fixed 的变化。

---

### 最终完整方法

\[
\boxed{
D=
Soft+Online
}
\]

如果 D 获得最好结果，则可以作为最终候选方法。

但不要预设 D 一定最好。

实验结果决定最终模型。

---

# 二十、Online Clustering 的完整训练循环

正式实现：

```text
Stage-2 checkpoint
        |
        v
初始化 K=2 centers
初始化 adv_domain_assignment
初始化固定 triplet_domain_assignment
        |
        v
Warmup training
Epoch 1 ~ 10
        |
        v
正常 Student Training
Detection + FAB + GRL + K-WAY
        |
        v
Epoch 10
        |
        v
Student.eval()
+ torch.no_grad()
+ Source Training Set
+ Disable Random Augmentation
        |
        v
feat1
        |
        v
μ / σ
        |
        v
256-d style feature
        |
        v
Stage-1 StandardScaler.transform
        |
        v
K=2 K-Means
        |
        v
Cluster ID Alignment
        |
        v
New centers
        |
        v
Recompute distances
        |
        +-----------------------+
        |                       |
        v                       v
Hard assignment          Soft assignment
argmin(d)                softmax(-d/τ)
        |                       |
        +-----------+-----------+
                    |
                    v
          adv assignment cache
                    |
                    v
          Resume Student Training
                    |
                    v
Epoch 15 / 20 / 25 / ...
                    |
                    v
             Repeat Refresh
```

---

# 二十一、Online Refresh 的计算原则

Online Refresh 可以比较昂贵，因为需要：

\[
\text{Source Training Set}
\rightarrow
Student
\rightarrow
feat1
\]

全量提取。

因此：

\[
\boxed{
T=5\ epochs
}
\]

作为第一版默认设置。

但这个值只是：

> **计算成本与 representation drift 之间的工程折中。**

不是声称：

> “5 epoch 是理论最优值”。

如果需要进一步研究更新频率，只允许在后续补充实验中测试：

\[
T\in\{1,5,10\}
\]

并优先观察：

\[
\Delta C_t
\]

以及 assignment change rate。

主实验不要一开始扩展过多更新频率组合。

---

# 二十二、Online 过程必须记录机制指标

为了解释 Online 为什么可能有效，不只保存最终 mAP。

每次 refresh 记录：

## 22.1 Center Shift

\[
\boxed{
S_t=
\frac{
\|C_t-C_{t-1}\|_F
}{
\|C_{t-1}\|_F+\epsilon
}
}
\]

其中：

\[
C_t=
[c_0^{(t)},c_1^{(t)}]
\]

---

## 22.2 Hard Assignment Change Rate

\[
\boxed{
R_t=
\frac1N
\sum_i
\mathbf{1}
[
y_i^{(t)}
\neq
y_i^{(t-1)}
]
}
\]

---

## 22.3 Soft Assignment Drift

对于 Soft：

\[
\boxed{
Q_t=
\frac1N
\sum_i
\|
p_i^{(t)}
-
p_i^{(t-1)}
\|_1
}
\]

这些指标用于回答：

> Student 训练过程中潜在域结构到底发生了多大变化？

以及：

> Online Refresh 是否真的在追踪 representation drift？

---

# 二十三、评价指标必须与 MAMDG 既有口径一致

当前道路病害检测实验沿用：

\[
\boxed{mAP@0.5}
\]

并保持七个数据域的统一报告。

七个域：

1. Japan；
2. US；
3. India；
4. Norway；
5. Czech；
6. China-D；
7. China-M。

---

## 23.1 Seven-domain Average

主结果保持与现有论文一致：

\[
\boxed{
Avg_7=
\frac{
mAP_{JP}
+mAP_{US}
+mAP_{IN}
+mAP_{NO}
+mAP_{CZ}
+mAP_{ChinaD}
+mAP_{ChinaM}
}{7}
}
\]

该指标作为：

\[
\boxed{\text{主表平均指标}}
\]

---

## 23.2 Unseen Target Average

另外报告：

\[
\boxed{
Avg_4=
\frac{
mAP_{NO}
+mAP_{CZ}
+mAP_{ChinaD}
+mAP_{ChinaM}
}{4}
}
\]

用于专门分析：

> **四个未参与训练的目标域上的 Domain Generalization 性能。**

---

## 23.3 两个指标不能混称

必须明确：

- `Avg. 7` = 七域等权平均；
- `Unseen Target Avg. 4` = 四个 unseen target domains 等权平均。

禁止将二者都简称为：

> “Average mAP”。

---

# 二十四、主实验结果表

建议最终形成：

| Method | Japan | US | India | Norway | Czech | China-D | China-M | Avg. 7 | Unseen Target Avg. 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8 Baseline | | | | | | | | | |
| Stage-2 Hard + Fixed | | | | | | | | | |
| Soft + Fixed | | | | | | | | | |
| Hard + Online | | | | | | | | | |
| Soft + Online | | | | | | | | | |

所有模型：

- 相同训练数据；
- 相同 detector；
- 相同训练 epoch；
- 相同输入尺寸；
- 相同 detection loss；
- 相同 FAB Triplet；
- 相同优化器；
- 相同数据预处理；
- 相同 evaluation protocol。

唯一改变：

\[
\boxed{
Hard/Soft
+
Fixed/Online
}
\]

---

# 二十五、随机种子与重复实验

如果计算资源允许，核心 A/B/C/D 均建议使用相同的：

\[
seed
\]

并保持训练设置完全一致。

若资源允许进行多次运行：

\[
3\ seeds
\]

报告：

\[
mean\pm std
\]

若计算资源有限：

- 先用统一 seed 完成 A/B/C/D；
- 对最终最好方法与最强 baseline 再进行多 seed 验证。

---

# 二十六、严格禁止的修改

本阶段 Codex 不得擅自加入以下组件：

### 1. EMA Teacher

禁止：

\[
Student\rightarrow EMA\ Teacher
\]

---

### 2. Pseudo Bounding Box

禁止加入：

- pseudo labels；
- teacher boxes；
- consistency detection loss。

---

### 3. Soft K-Means Center Update

禁止：

\[
c_k=
\frac{
\sum_i p_{ik}z_i
}{
\sum_i p_{ik}
}
\]

作为 C/D 的主实验中心更新机制。

---

### 4. Dynamic Temperature

禁止：

\[
\tau_t
=
f(\Delta_t)
\]

正式训练过程中动态改变 temperature。

---

### 5. Triplet Domain Label Online Update

禁止：

\[
Online\ clustering
\rightarrow
FAB\ domain\ grouping
\]

---

### 6. Target Domain Clustering

禁止：

将：

- Norway；
- Czech；
- China-D；
- China-M

加入任何聚类或超参数选择。

---

### 7. 重新搜索 K

本阶段：

\[
\boxed{K=2}
\]

固定。

---

### 8. 使用 feat3 进行潜在域聚类

潜在域发现始终使用：

\[
\boxed{feat1\rightarrow\mu/\sigma}
\]

K-WAY 对抗始终使用：

\[
\boxed{feat3}
\]

二者职责不能交换。

---

# 二十七、最终方法的数据流

最终 Soft + Online：

```text
                       Source Training Image
                                |
                                v
                           Student
                                |
                +---------------+---------------+
                |                               |
                v                               v
              feat1                           feat3
                |                               |
             μ / σ                              |
                |                               |
        256-d Style Feature                     |
                |                               |
      Stage-1 Fixed Scaler                      |
                |                               |
                v                               v
       Online K=2 K-Means                     GRL
                |                               |
         Cluster Centers                        v
                |                         K-WAY D
                |                               |
        Distance to Centers                     |
                |                               |
        +-------+-------+                       |
        |               |                       |
        v               v                       |
     Hard y_i        Soft p_i -----------------+
                                                |
                                                v
                                        Domain Adversarial Loss


同时：

Stage-2 Fixed Triplet Domain Grouping
                |
                v
           FAB Triplet
                |
                v
             Student
```

---

# 二十八、理论与方法依据

## 28.1 MMLD

Matsuura & Harada 的 MMLD 说明：

1. 可以利用低层卷积特征统计构造 domain-discriminative representation；
2. 可以在训练过程中重新提取这些特征；
3. 可以周期性重新聚类；
4. 需要解决重新聚类造成的 cluster ID permutation；
5. 重新得到 pseudo-domain labels 后继续进行 domain generalization training。

因此，MMLD 为本方案的：

\[
\boxed{
Student\text{-}driven\ Online\ Re-clustering
}
\]

提供直接的方法依据。

本项目并非复制 MMLD，而是将其“迭代潜在域发现”思想迁移到当前道路病害检测与 K-WAY 对抗框架中。

---

## 28.2 Soft K-Means / Responsibility

Soft K-Means 提供：

\[
p_{ik}
\propto
\exp(-d_{ik}/\tau)
\]

的 soft assignment 思路。

本项目只采用其：

\[
\boxed{\text{distance-based soft assignment}}
\]

而不在主实验中采用其 soft centroid update。

---

## 28.3 DANN / GRL

K-WAY 判别器仍然遵循 domain-adversarial learning：

\[
feat3
\rightarrow
GRL
\rightarrow
D_{K-way}
\]

判别器尝试预测 latent domain，而 feature extractor 在 GRL 作用下学习使 latent-domain discrimination 困难的表示。

因此本阶段并没有改变 MAMDG 的整体优化框架，只改变：

\[
\boxed{
\text{latent-domain supervision}
}
\]

---

# 二十九、Codex 最终执行顺序

必须按照以下顺序执行。

## Step 0：代码基线检查

确认当前 Stage-2：

- K=2；
- 单 K-WAY discriminator；
- GRL；
- Detection Loss；
- FAB Triplet；
- Stage-1 scaler；
- Stage-2 latent-domain labels；
- 当前最佳 checkpoint。

---

## Step 1：先验诊断

不训练：

\[
d_0,d_1,\Delta,\gamma
\]

以及：

\[
\alpha\in\{0.25,0.5,1,2\}
\]

的 soft assignment sensitivity。

保存：

- CSV；
- histogram；
- summary JSON/Markdown。

---

## Step 2：实现统一 Online Clustering Module

建议独立实现：

```text
latent_domain_online.py
```

核心接口至少包括：

```python
extract_style_features()
fit_kmeans()
align_cluster_ids()
compute_distances()
compute_hard_assignment()
compute_soft_assignment()
refresh_latent_domains()
```

---

## Step 3：实现 Assignment Mode

配置：

```yaml
assignment_mode:
  hard
  soft
```

---

## Step 4：实现 Online Mode

配置：

```yaml
online_clustering:
  enabled: true / false
  warmup_epochs: 10
  update_interval: 5
  K: 2
```

---

## Step 5：固定 Triplet Domain Assignment

代码层面明确分离：

```text
adv_domain_assignment
triplet_domain_assignment
```

不得共用一个可变 label cache。

---

## Step 6：执行 A/B/C/D

严格：

```text
A = hard + fixed
B = soft + fixed
C = hard + online
D = soft + online
```

---

## Step 7：记录机制指标

每次 Online Refresh：

```text
epoch
cluster centers
center shift
cluster sizes
hard assignment change rate
soft assignment drift
mean entropy
```

---

## Step 8：统一 Evaluation

每个模型均报告：

- Japan；
- US；
- India；
- Norway；
- Czech；
- China-D；
- China-M；
- Avg. 7；
- Unseen Target Avg. 4。

---

# 三十、最终论文故事

如果实验结果支持，最终可以形成：

> 第一阶段发现，原始国家域并不能充分刻画源域之间的风格差异，因此基于浅层特征统计发现两个更加稳定的潜在域。

↓

> 第二阶段进一步证明，可以用单一 K-WAY 判别器替代原有多专家、多判别器的国家域对抗结构，使潜在域信息能够直接用于域对抗学习。

↓

> 第三阶段进一步考虑单个样本的潜在域归属并非始终具有绝对确定性，因此将离散 Hard assignment 扩展为基于距离的 Soft latent-domain assignment。

↓

> 同时，随着 Student 持续学习，其浅层风格表示会发生变化，因此第一阶段得到的固定潜在域中心可能无法始终准确描述当前表示空间。由此引入 Student-driven periodic online re-clustering。

↓

> 最终形成：

\[
\boxed{
\text{Latent Domain Discovery}
+
\text{Soft Assignment}
+
\text{Online Re-clustering}
+
\text{Single K-WAY Adversarial Learning}
}
\]

其中：

- **K=2**：第一阶段确定；
- **K-WAY**：第二阶段确定；
- **Soft**：解决样本级潜在域归属不确定性；
- **Online**：解决训练过程中的 latent-domain representation drift；
- **FAB Triplet**：保持 Stage-2 固定，作为控制变量。

---

# 三十一、本阶段最核心的实验原则

最终需要 Codex 严格遵守下面这句话：

> **第三阶段不是重新设计 MAMDG，而是在已经验证的“潜在域 + 单 K-WAY 判别器”基础上，仅研究两个正交因素：潜在域 assignment 从 Hard 变为 Soft，以及潜在域中心从 Fixed 变为 Online。Soft 不改变 cluster center 的估计方式，Online 不改变 FAB Triplet 的域分组，Temperature 在正式训练过程中固定，所有潜在域更新均只使用 Source Training Set。**

因此最终：

\[
\boxed{
A=Hard+Fixed
}
\]

\[
\boxed{
B=Soft+Fixed
}
\]

\[
\boxed{
C=Hard+Online
}
\]

\[
\boxed{
D=Soft+Online
}
\]

构成严格的：

\[
\boxed{
2\times2
\text{ Factorial Ablation}
}
\]

这就是第三阶段的正式实验框架。
