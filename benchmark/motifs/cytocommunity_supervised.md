# CytoCommunity (Supervised)

One region is one graph. \(N\) is the number of cells in that region. The region label \(Y_r\in\{0,1\}\) depends on the motif and is used only while training. The window pseudo-label \(y_w\) is used only when the test windows are scored. The neighbor count \(k\) and the TCN upper bound \(K\) are different parameters.

Shared settings, taken from the existing unsupervised model unless noted:

| Symbol | Value | Role |
| --- | --- | --- |
| \(d\) | 32 | Embedding width |
| GCN depth | 2 | Cell graph |
| MLP depth | 2 | Soft assignment |
| \(K\) | 10 | Maximum number of TCNs |
| \(k\) | 5, 10, or 20 | Nearest neighbors |
| \(T\) | 20 | Independent runs |
| Epochs | 200 | Fixed; no early stopping |
| Optimizer | Adam, learning rate \(10^{-3}\), weight decay 0 | All trained stages |
| \(\beta\) | 0.9 | Fixed loss weight, not a parameter |

Run \(t\) uses seed \(\mathrm{seed}+t\). The reference run is \(t=1\).

## 1. Cellular spatial graph

Connect each cell to its \(k\) Euclidean nearest neighbors in microns. Cells are nodes.

$$
A_{ij}=
\begin{cases}
1, & \text{if } j \text{ is one of the } k \text{ nearest neighbors of } i,\; j\neq i,\\
0, & \text{otherwise.}
\end{cases}
$$

\(A\in\mathbb{R}^{N\times N}\). Make the graph undirected:

$$
A=\max(A,A^{T}).
$$

\(D\) is the diagonal degree matrix of this \(A\),

$$
D_{ii}=\sum_{j}A_{ij}.
$$

MinCut uses \(A\) and \(D\). The cell GCN uses \(\tilde{A}=A+I\) and does not write those self-loops back into \(A\).

## 2. GNN feature embedding

The node-feature matrix \(X\in\mathbb{R}^{N\times m}\) contains the cell-type indicators present in this region and the marker expression. Missing expression is filled with the median inside the region. Set \(H^{(0)}=X\).

The two cell-GCN layers have parameters

$$
W^{(0)}\in\mathbb{R}^{m\times d},\; b^{(0)}\in\mathbb{R}^{d},
\qquad
W^{(1)}\in\mathbb{R}^{d\times d},\; b^{(1)}\in\mathbb{R}^{d}.
$$

With \(\tilde{A}=A+I\) and \(\tilde{D}\) the degree matrix of \(\tilde{A}\),

$$
H^{(l+1)}
=
\operatorname{ReLU}\!\left(
\tilde{D}^{-\frac12}\tilde{A}\tilde{D}^{-\frac12}
\big(H^{(l)}W^{(l)}+\mathbf{1}{b^{(l)}}^{\mathsf T}\big)
\right),
\qquad l=0,1.
$$

The embedding is the output of the second layer, \(Z=H^{(2)}\in\mathbb{R}^{N\times d}\). Each row is one cell. \(W^{(l)}\) and \(b^{(l)}\) are the layer parameters, not the embedding.

## 3. Soft TCN assignment

The assignment MLP has parameters

$$
W_{a}^{(1)}\in\mathbb{R}^{d\times d},\; b_{a}^{(1)}\in\mathbb{R}^{d},
\qquad
W_{a}^{(2)}\in\mathbb{R}^{d\times K},\; b_{a}^{(2)}\in\mathbb{R}^{K}.
$$

$$
S
=
\operatorname{Softmax}\!\left(
\operatorname{ReLU}\!\big(ZW_{a}^{(1)}+\mathbf{1}{b_{a}^{(1)}}^{\mathsf T}\big)\,W_{a}^{(2)}
+\mathbf{1}{b_{a}^{(2)}}^{\mathsf T}
\right).
$$

\(S\in\mathbb{R}^{N\times K}\). \(S_{ij}\) is the probability that cell \(i\) belongs to TCN \(j\). \(K=10\) is the preset upper bound. Column indices are \(0,\ldots,K-1\) in code and \(1,\ldots,K\) in the sums below; the two numberings name the same \(K\) columns.

## 4. Region loss

MinCut is computed on the cell graph. It does not use the pooled matrices. \(\operatorname{Tr}(\cdot)\) is the trace, \(\|\cdot\|_{F}\) is the Frobenius norm, and \(I_{K}\) is the \(K\times K\) identity.

$$
L_{\mathrm{MinCut}}
=
-\frac{\operatorname{Tr}(S^{\mathsf T}AS)}{\operatorname{Tr}(S^{\mathsf T}DS)}
+
\left\|
\frac{S^{\mathsf T}S}{\|S^{\mathsf T}S\|_{F}}-\frac{I_{K}}{\sqrt{K}}
\right\|_{F}.
$$

The first term increases connectivity inside a TCN. The second term keeps the soft memberships distinct and stops one column from taking every cell.

The region probability is computed from a coarsened graph with \(K\) nodes, one node per TCN. \(Z\) is the cell embedding from Section 2, \(S\) is the soft assignment from Section 3, and \(A\) is the symmetrized cell adjacency from Section 1.

$$
Z^{\mathrm{Pooled}}=S^{\mathsf T}Z,
\qquad
A^{\mathrm{Pooled}}=S^{\mathsf T}AS.
$$

\(Z^{\mathrm{Pooled}}\in\mathbb{R}^{K\times d}\) and \(A^{\mathrm{Pooled}}\in\mathbb{R}^{K\times K}\). One row of \(Z^{\mathrm{Pooled}}\) is one TCN. An entry of \(A^{\mathrm{Pooled}}\) is a real-valued connection strength. Set \(\tilde{A}^{\mathrm{Pooled}}=A^{\mathrm{Pooled}}+I\), and let \(\tilde{D}_{\mathrm{Pooled}}\) be its degree matrix. The coarsened layer has its own parameters

$$
W^{\mathrm{Pooled}}\in\mathbb{R}^{d\times d},
\qquad
b^{\mathrm{Pooled}}\in\mathbb{R}^{d},
$$

and

$$
H^{\mathrm{Pooled}}
=
\operatorname{ReLU}\!\left(
\tilde{D}_{\mathrm{Pooled}}^{-\frac12}
\tilde{A}^{\mathrm{Pooled}}
\tilde{D}_{\mathrm{Pooled}}^{-\frac12}
\big(Z^{\mathrm{Pooled}}W^{\mathrm{Pooled}}+\mathbf{1}{b^{\mathrm{Pooled}}}^{\mathsf T}\big)
\right).
$$

\(H^{\mathrm{Pooled}}\in\mathbb{R}^{K\times d}\). The region vector \(h_{r}\in\mathbb{R}^{d}\) is the mean of these \(K\) rows. This average has no parameters.

The region head has parameters

$$
W_{r}^{(1)}\in\mathbb{R}^{d\times d},\; b_{r}^{(1)}\in\mathbb{R}^{d},
\qquad
w_{r}\in\mathbb{R}^{d},\; b_{r}\in\mathbb{R}.
$$

$$
p_{r}
=
\sigma\!\left(
\operatorname{ReLU}\!\big(h_{r}^{\mathsf T}W_{r}^{(1)}+{b_{r}^{(1)}}^{\mathsf T}\big)\,w_{r}
+b_{r}
\right).
$$

\(p_{r}\) is the probability that the region has label \(Y_{r}=1\). The training loss is

$$
L=\beta L_{\mathrm{MinCut}}+(1-\beta)\,\mathrm{BCE}(p_{r},Y_{r}),
\qquad
\beta=0.9.
$$

\(\beta\) is constant. Regions with \(Y_{r}\notin\{0,1\}\) are left out of \(L\).

One parameter set is shared by every training region in the fold. An epoch computes \(L\) on each of those regions and averages the region losses. The updated quantities are the fourteen arrays

$$
W^{(0)},b^{(0)},W^{(1)},b^{(1)},\;
W_{a}^{(1)},b_{a}^{(1)},W_{a}^{(2)},b_{a}^{(2)},\;
W^{\mathrm{Pooled}},b^{\mathrm{Pooled}},\;
W_{r}^{(1)},b_{r}^{(1)},w_{r},b_{r}.
$$

## 5. Hard assignment and ensemble

After the shared model has been trained, run the whole training procedure independently \(T=20\) times. Run \(t\) produces a soft matrix \(S^{(t)}\) and hard labels

$$
y_{i}^{(t)}=\arg\max_{j}S^{(t)}_{ij}.
$$

Column order changes from run to run. \(\pi^{(t)}\) is the map from a community id in run \(t\) to the community id in run 1 that names the same TCN. It is not indexed by a cell. Run 1 is fixed:

$$
\tilde{y}_{i}^{(1)}=y_{i}^{(1)},
\qquad
\tilde{y}_{i}^{(t)}=\pi^{(t)}\!\big(y_{i}^{(t)}\big)\quad(t>1).
$$

Build \(\pi^{(t)}\) once from the training regions of the fold. Pool their cells and count co-occurrence

$$
C_{ab}=\#\{i:y_{i}^{(1)}=a,\; y_{i}^{(t)}=b\}.
$$

The Hungarian algorithm on \(-C\) chooses the bijection that maximizes the number of cells whose two labels agree. Apply that same \(\pi^{(t)}\) to every region in the fold, including test regions. Do not estimate a new map inside a test region.

The voted cell label is

$$
y_{i}^{\mathrm{final}}
=
\operatorname{Mode}\big(\tilde{y}_{i}^{(1)},\ldots,\tilde{y}_{i}^{(T)}\big).
$$

Ties take the smaller id. The cell table stores \(y_{i}^{\mathrm{final}}\).

The same map reorders the columns of \(S^{(t)}\). The aligned matrix still has \(K\) columns. A reference column that run \(t\) does not match is filled with zeros; ids beyond \(K\) are not created. The ensemble soft assignment is

$$
\bar{S}=\frac{1}{T}\sum_{t=1}^{T}S^{(t)}_{\cdot,\,\pi^{(t)}}.
$$

\(\bar{S}\in\mathbb{R}^{N\times K}\). Row \(i\) is cell \(i\)'s average aligned probability over the \(K\) TCNs. \(\tilde{y}_{i}^{(t)}\) is used only in the mode. It does not enter the window vector below.

## 6. Window composition

Windows are the existing 100 μm squares with a 50 μm step. A square is the half-open box \([\mathrm{origin},\mathrm{origin}+100)\). For window \(w\), \(C_{w}\) is the set of cells inside it and \(m_{w}=|C_{w}|\). Rows of \(\bar{S}\) and cells in \(C_{w}\) are the same cell order. Windows with \(m_{w}=0\) are omitted.

The window composition is the \(K\)-vector

$$
q_{w,j}=\frac{1}{m_{w}}\sum_{i\in C_{w}}\bar{S}_{ij},
\qquad
j=1,\ldots,K,
\qquad
q_{w}\in\mathbb{R}^{K}.
$$

\(q_{w,j}\) is the average probability that cells in the window belong to TCN \(j\). The \(K\) entries sum to 1 when every aligned row of \(\bar{S}\) sums to 1. The window label is

$$
\mathrm{predicted\_window\_label}_{w}=\arg\max_{j}q_{w,j}.
$$

\(k\in\{5,10,20\}\) is not the length of \(q_{w}\). That length is \(K=10\).

## 7. Learning and predicting

Each motif is trained separately, because \(Y_{r}\) changes with the motif. Split patients into five folds, using the same patient split as the other window methods.

For one fold:

1. Minimize \(L\) on the training patients' regions for each of the \(T\) runs. The fourteen parameters above are shared inside a run and are not shared with a test patient.
2. Freeze each run. Forward every training and test region, align columns with the training-set map \(\pi^{(t)}\), and form \(\bar{S}\) and \(q_{w}\).
3. Fit the window readout on training windows only. Its parameters are \(\alpha\in\mathbb{R}^{K}\) and \(b\in\mathbb{R}\). The target of window \(w\) is the label \(Y_{r}\) of its region, so every window in a region shares one target.

$$
p_{w}=\sigma(\alpha^{\mathsf T}q_{w}+b).
$$

The readout loss averages BCE inside each region, then averages those region means, so a large region does not dominate. Adam uses learning rate \(10^{-3}\) and weight decay 0. \(q_{w}\), \(\bar{S}\), and the fourteen graph parameters stay fixed.

The test score is this probability,

$$
s_{w}=\sigma(\alpha^{\mathsf T}q_{w}+b).
$$

\(s_{w}\) is the probability that the window's TCN composition looks like a positive region. It is not a TCN id.

Score only the test patients. Drop non-finite scores. Inside a test region, compute AUROC of \(s_{w}\) against \(y_{w}\), and the precision of the highest-scoring 20% of windows. A region contributes only when it has at least six labeled windows and both labels are present.
