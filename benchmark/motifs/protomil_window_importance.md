# ProtoMIL 窗口重要性

一个区域是一个包，包里的一个窗口是一个实例。区域标签 \(Y_r\in\{0,1\}\) 只在训练时使用，窗口伪标签 \(y_w\) 只在打分时使用。每个 motif 单独训练，因为 \(Y_r\) 随 motif 改变。

窗口重要性是该窗口在两类 softmax 的 logit 差里的加性份额。正类概率只依赖 \(\eta_1-\eta_0\)，而

$$
\eta_1-\eta_0
=
\sum_i a_i\, h_i^{\mathsf T}(w_1-w_0)
+
(b_1-b_0).
$$

截距与窗口无关。窗口 \(i\) 的分数是

$$
s_i
=
a_i\, h_i^{\mathsf T}(w_1-w_0).
$$

同一区域内按 \(s_i\) 从高到低排列，与 \(y_w\) 计算 AUROC，并计算有标签窗口中最高 \(20\%\) 的精度。留一下降 \(s_i^{\mathrm{loo}}\) 用同一套区域内指标另记一行。

图中从原型层往下的计算保持原样。实例在本数据里是窗口特征向量，所以图中的 ResNet-18 干路对应下面的 \(f_{\mathrm{conv}}\)：它把一个向量映射成 \(M\) 个部件，部件集合就是图中的 \(Z_{x_i}\)。

| 图中的块 | 本方案中的对象 |
| --- | --- |
| \(x_i\)，图像块 | 窗口特征向量 \(x_i\in\mathbb{R}^{m}\) |
| ResNet-18 + \(2\times(1\times 1)\) Conv，末尾 Sigmoid | 两层 ReLU 全连接，接两个跨部件共享的 \(1\times 1\)，末尾 Sigmoid |
| \(Z_{x_i}\)，形状 \(H\times W\times D\) | \(M\) 个部件，每个部件属于 \((0,1)^{D}\) |
| \(p\in P\)，可学习的类别原型 | 每一类 \(K_p\) 个可学习原型，类别归属固定 |
| \(h_i\)，对每个原型在部件上取最大相似度 | 同图 |
| \(a_i\)，AbMILP 门控注意力 | 注意力的输入是 \(h_i\) |
| \(h_{\mathrm{bag}}=\sum_i a_i h_i\) | 同图 |
| \(\tilde y=\mathrm{softmax}(h_{\mathrm{bag}}^{\mathsf T}W_g)\) | 同图，另加截距 \(b\) |
| \(L_{\mathrm{CE}}+\lambda_1 L_{\mathrm{Clst}}+\lambda_2 L_{\mathrm{Sep}}\) | 同图，\(y=Y_r\) |

## 1. 数据与划分

窗口是已有的 \(100\,\mu\mathrm{m}\) 半开方窗，步长 \(50\,\mu\mathrm{m}\)，按 `window_id` 排序后装入包。模型输入只有选定特征族拼成的向量。默认四族是 `composition`、`density`、`mixing`、`point_pattern`，列的选取与其他窗口方法相同。`cx_um`、`cy_um` 只在把分数写回窗口时使用。

特征在进入 \(f_{\mathrm{conv}}\) 之前，用该折训练窗口拟合的中位数填补缺失，再做 z-score。均值和标准差在填补之后计算，标准差低于 \(10^{-8}\) 的列改记为 1。验证窗口只用这一套统计量。

按病人做五折，分层变量是 \(Y_r\)，随机种子 0，与其他窗口方法共用 `safe_patient_kfold`。第 \(k\) 折的模型种子是 \(k\)。训练折里 \(Y_r\) 只有一个类别时，这一折跳过。一个区域没有窗口时不进入模型。

## 2. 固定设置

这些量在所有数据集上共用，不按数据集搜索。

| 符号 | 取值 | 作用 |
| --- | --- | --- |
| \(M\) | 4 | 每个窗口的部件数 |
| 主干宽度 | 64 | 两层 ReLU 与第一个 \(1\times 1\) |
| \(D\) | 32 | 部件与原型的维度 |
| \(A\) | 32 | 门控注意力的隐层宽度 |
| \(K_p\) | 5 | 每一类的原型个数，\(\lvert P\rvert=10\) |
| \(\varepsilon\) | \(10^{-4}\) | 相似度的分母稳定项 |
| \(\lambda_1\) | 0.8 | \(L_{\mathrm{Clst}}\) 的系数 |
| \(\lambda_2\) | 0.08 | \(L_{\mathrm{Sep}}\) 的系数 |
| 优化器 | Adam，学习率 \(10^{-4}\)，weight decay 0 | 全部可训练参数 |
| Epochs | 80 | 上限 |
| Patience | 15 | 训练损失不再下降则停 |
| 投影间隔 | 10 个 epoch | 把原型替换为同类最近部件 |
| 最少有标签窗口 | 6 | 一个区域参与打分的下限 |
| 通过线 | AUROC 均值 \(\ge 0.60\)，precision@20% \(\ge 0.70\) | 与现有窗口评测相同 |

## 3. 卷积提取 \(f_{\mathrm{conv}}\)

记缩放后的窗口为 \(x\in\mathbb{R}^{m}\)。主干是

$$
u^{(1)}=\operatorname{ReLU}(W^{(1)}x+b^{(1)}),
\qquad
u^{(2)}=\operatorname{ReLU}(W^{(2)}u^{(1)}+b^{(2)}),
$$

其中 \(W^{(1)}\in\mathbb{R}^{64\times m}\)，\(W^{(2)}\in\mathbb{R}^{64\times 64}\)。把 \(u^{(2)}\) 线性抬成 \(M\) 个槽位并整形：

$$
T^{(0)}=\operatorname{reshape}\!\big(W^{(3)}u^{(2)}+b^{(3)},\, M\times 64\big),
\qquad
W^{(3)}\in\mathbb{R}^{(M\cdot 64)\times 64}.
$$

随后两个 \(1\times 1\) 在 \(M\) 个槽位上共享权重。第一个后面是 ReLU，第二个后面是 Sigmoid：

$$
T^{(1)}=\operatorname{ReLU}(T^{(0)}W^{(4)}+\mathbf{1}{b^{(4)}}^{\mathsf T}),
\qquad
Z=\sigma(T^{(1)}W^{(5)}+\mathbf{1}{b^{(5)}}^{\mathsf T}).
$$

\(W^{(4)}\in\mathbb{R}^{64\times 64}\)，\(W^{(5)}\in\mathbb{R}^{64\times D}\)，\(Z\in(0,1)^{M\times D}\)。窗口 \(x_i\) 的部件集合是 \(Z\) 的行，

$$
Z_{x_i}=\{z_{i,1},\ldots,z_{i,M}\},\qquad z_{i,r}\in(0,1)^{D}.
$$

这就是图中的 \(Z_{x_i}\)。图中对空间位置取最大或最小，这里改为对这 \(M\) 个部件取最大或最小。

## 4. 原型层 \(f_{\mathrm{proto}}\)

\(P=P^{0}\cup P^{1}\)，两类互斥，每类 \(K_p\) 个原型，原型属于 \(\mathbb{R}^{D}\)。类别归属在初始化时定死：\(p\in P^{c}\) 始终属于类别 \(c\)。归属不由 \(W_g\) 推断。

对一个部件 \(z\) 和一个原型 \(p\)，相似度沿用图中的定义，对数是自然对数：

$$
g(z,p)
=
\ln\frac{\lVert z-p\rVert_2^2+1}{\lVert z-p\rVert_2^2+\varepsilon}.
$$

\(g\) 随 \(\lVert z-p\rVert_2^2\) 严格减小。窗口 \(i\) 对全部原型的相似度是

$$
h_i
=
\Big(
\max_{z\in Z_{x_i}} g(z,p)
\Big)_{p\in P}
\in\mathbb{R}^{\lvert P\rvert}.
$$

因此对固定的 \(p\)，

$$
\arg\max_{z\in Z_{x_i}} g(z,p)
=
\arg\min_{z\in Z_{x_i}}\lVert z-p\rVert_2^2.
$$

原型层选中的部件和聚类、分离损失里内层最小值选中的部件是同一个。外层对原型的最小值只出现在损失里。

初始化发生在 \(f_{\mathrm{conv}}\) 随机初始化之后、第一轮更新之前。对类别 \(c\)，从 \(Y_r=c\) 的训练窗口的全部部件中均匀抽取 \(K_p\) 个 \(z\)，依次赋给 \(P^{c}\)。

之后每 10 个 epoch，以及早停恢复权重之后，做一次投影。对每个 \(p\in P^{c}\)，用训练折里 \(Y_r=c\) 的窗口部件替换它：

$$
p
\leftarrow
\arg\min_{z}\,\lVert z-p\rVert_2^2,
$$

最小值遍历这些窗口的 \(M\) 个部件。投影使保存下来的原型等于某个训练窗口的某个部件。两次投影之间，原型随梯度更新。

## 5. 门控注意力与包预测

注意力读入 \(h_i\)，不读入 \(z_{i,r}\)。\(V,U\in\mathbb{R}^{A\times\lvert P\rvert}\)，\(w\in\mathbb{R}^{A}\)，三处都没有偏置：

$$
e_i
=
w^{\mathsf T}
\big(
\tanh(V h_i)\odot \sigma(U h_i)
\big),
\qquad
a_i
=
\frac{\exp(e_i)}{\sum_j\exp(e_j)}.
$$

包表示与图中一致，

$$
h_{\mathrm{bag}}
=
\sum_i a_i h_i
\in\mathbb{R}^{\lvert P\rvert}.
$$

分类层是 \(W_g\in\mathbb{R}^{\lvert P\rvert\times 2}\) 和截距 \(b\in\mathbb{R}^{2}\)：

$$
\eta
=
h_{\mathrm{bag}}^{\mathsf T}W_g+b,
\qquad
\tilde y
=
\mathrm{softmax}(\eta).
$$

列 0 对应 \(Y_r=0\)，列 1 对应 \(Y_r=1\)。记 \(w_c=W_g[:,c]\)。\(W_g\) 不加非负或按类置零的约束，交叉类权重可以非零。\(s_i\) 用的是分类器实际使用的 \(w_1-w_0\)，因此这些交叉权重会进入窗口分数。

## 6. 损失

一个包 \(X\) 的标签是该区域的 \(y=Y_r\)。交叉熵是

$$
L_{\mathrm{CE}}(\tilde y, y)=-\ln \tilde y_{y}.
$$

聚类项和分离项按图中的写法，距离是平方欧氏距离：

$$
L_{\mathrm{Clst}}
=
\frac{1}{\lvert X\rvert}
\sum_{x_i\in X}
a_i
\cdot
\min_{p\in P^{y}}
\min_{z\in Z_{x_i}}
\lVert z-p\rVert_2^2,
$$

$$
L_{\mathrm{Sep}}
=
-\,
\frac{1}{\lvert X\rvert}
\sum_{x_i\in X}
a_i
\cdot
\min_{p\notin P^{y}}
\min_{z\in Z_{x_i}}
\lVert z-p\rVert_2^2.
$$

\(a_i\) 已经过 softmax。\(1/\lvert X\rvert\) 仍保留。硬最小值只把梯度传给被选中的那一个原型和那一个部件。\(a_i\) 依赖 \(h_i\)，梯度也经过注意力。

一个区域的损失是

$$
L
=
L_{\mathrm{CE}}
+
\lambda_1 L_{\mathrm{Clst}}
+
\lambda_2 L_{\mathrm{Sep}}.
$$

一个 epoch 的目标是训练区域上 \(L\) 的平均值，因此区域之间等权。\(y_w\) 不进入 \(L_{\mathrm{CE}}\)、\(L_{\mathrm{Clst}}\) 或 \(L_{\mathrm{Sep}}\)。

最小化 \(L_{\mathrm{Clst}}\) 使高注意力窗口的某个部件靠近本类原型。最小化 \(L_{\mathrm{Sep}}\) 使该距离的相反数变小，也就是使高注意力窗口离开最近的异类原型。

## 7. 训练

每一折在该折训练区域上拟合一个模型。一个 epoch 走完所有训练区域，做一次 Adam 更新。早停监视的是训练集上的平均 \(L\)，连续 15 个 epoch 没有下降超过 \(10^{-5}\) 就停止，并恢复损失最低的参数。恢复之后再做第 4 节的投影，然后才用于打分。打分阶段不更新 \(f_{\mathrm{conv}}\)、原型、注意力和 \(W_g\)。

包内窗口顺序固定为 `window_id` 升序。不使用 dropout。不按窗口数截断包。

## 8. 从一次前向读出窗口分数

对一个区域，先计算每个窗口的 \(Z_{x_i}\)、\(h_i\) 和 \(a_i\)，再计算 \(w_1-w_0\)。主分数是文首定义的份额

$$
s_i
=
a_i\, h_i^{\mathsf T}(w_1-w_0).
$$

它满足 \(\sum_i s_i=\eta_1-\eta_0-(b_1-b_0)\)。\(s_i\) 可以为负：该窗口把包推向类别 0。区域内排序允许负分数。

这个分数始终使用类别 1 的列，包括 \(Y_r=0\) 的区域。\(y_w=1\) 表示窗口带有该 motif，所以排序目标是“谁在把包推向 motif 阳性”，而不是“谁在解释当前预测类别”。

留一分数与现有注意力模型同一形式。设 \(\pi(X)=\tilde y_1\) 为包的正类概率。窗口不少于两个时，

$$
s_i^{\mathrm{loo}}
=
\pi(X)-\pi(X\setminus\{x_i\}).
$$

去掉 \(x_i\) 后，剩余窗口的 \(h_j\) 不变，注意力在剩余窗口上重新归一化，\(W_g\) 与原型不变。窗口少于两个时 \(s_i^{\mathrm{loo}}\) 记为缺失。

同一次前向还可以留下两个不进入主表的量，供之后对照：

$$
s_i^{\mathrm{attn}}=a_i,
\qquad
s_i^{\mathrm{proto}}
=
\max_{p\in P^{1}} h_{i,p}.
$$

\(s_i^{\mathrm{attn}}\) 是门控权重，\(s_i^{\mathrm{proto}}\) 是该窗口与阳性原型的最大相似度，不乘注意力。主表只使用 \(s_i\) 和 \(s_i^{\mathrm{loo}}\)。

对阳性原型 \(p^{\star}=\arg\max_{p\in P^{1}} h_{i,p}\)，部件

$$
r^{\star}
=
\arg\max_{r\in\{1,\ldots,M\}} g(z_{i,r}, p^{\star})
$$

是这个窗口用来命中 \(p^{\star}\) 的槽位。\(r^{\star}\) 不参与 AUROC。投影记录的训练窗口给出 \(p^{\star}\) 对应的实物窗口。

## 9. 评测

只给验证折里的区域打分。一个区域至少有 6 个取值为 0 或 1 的 \(y_w\)，并且两个取值都出现，才进入指标。AUROC 在区域内部计算，再对区域取平均。precision@20% 只在这些有标签窗口上取分数最高的 \(20\%\)（个数向上取整，至少 1 个），看其中 \(y_w=1\) 的比例。窗口不跨区域合并。

汇总表与 `additive_mil` 的汇总行使用同一组列。每个数据集、每个 motif 写两行：

| method | 分数 |
| --- | --- |
| `protomil` | \(s_i\) |
| `protomil_loo` | \(s_i^{\mathrm{loo}}\) |

`feature_group` 是所选特征族用 `+` 连成的名字。结果写入 `results/pseudo_labels/mil_windows/protomil_localisation.csv`。
