# Prototype Learning Plan

## What is already fixed

ProtoMIL is already trained separately for each selected pair, with patient-level 5-fold CV (seed 0) and features `composition+density+mixing+point_pattern`. Each class has \(K_p=5\) prototypes, so a model has \(P^0\cup P^1\) and \(|P|=10\). The saved table `protomil_localisation.csv` stores only the scalar window score \(s_i\). It does not store a per-prototype score, so the steps below read \(h_{i,k}\) from the fold checkpoints.

Motif scores are the existing continuous `score_used`. They are not recomputed. On `bc_jackson2020`, the CD8 term inside `cd8_tumor_contact` is the same T-cell proxy already used in that score.

Overlap is computed inside one dataset. Motifs are not pooled across cohorts. The column count \(M\) is the number of selected motifs in that dataset:

| dataset | motifs in the matrix | \(M\) |
|---|---|---:|
| `bc_jackson2020` | `tumor_high`, `t_tumor_mixing`, `cd8_tumor_contact`, `macrophage_tumor_niche`, `apc_t_contact` | 5 |
| `hnc_wu2022` | `cd8_clustering`, `immune_exclusion` | 2 |
| `bc_metabric_ali2020` | `tumor_stroma_mixing`, `interface_immune` | 2 |
| `tnbc_wang2023` | `cd8_high` | 1 |

`tumor_high` and `cd8_high` are composition controls. The other columns are spatial motifs. Polysemanticity needs \(M\ge 2\), so TNBC is scored for on-target overlap only.

## 1. Sample pool

For one dataset, every window is scored out of fold: fold \(f\) uses the checkpoint that did not train on that window. Training windows are not used, because prototype projection copies training parts into \(P^c\).

The same window list \(\mathcal{U}\) is then used for every model. Let \(K=5\) be the number of **positive-class** prototypes. Negative-class prototypes stay out of this pool and out of the primary matrix.

$$
\mathcal{U}=\{w_1,\ldots,w_{N_s}\},\qquad 100\le N_s\le 200.
$$

Build \(\mathcal{U}\) in two parts, then drop duplicate `window_id`s.

* **Round-robin over positive prototypes.** For every already trained model on this dataset and each \(k\in P^1\), rank held-out windows by the prototype similarity \(h_{i,k}\). Walk the \(K\) lists in turn and keep a window the first time it appears. Stop at 100 unique windows. With \(K=5\), this is at most 100 windows, not \(5\times n\) counted with duplicates.
* **Density supplement.** From the remaining held-out windows with \(n_{\mathrm{cells}}\) at or above the held-out median, draw 50 windows at random (seed 0). If the round-robin already returned fewer than 100 windows, draw enough extra density windows to reach 100. Do not pass 150.

\(\mathcal{U}\) is enriched for high ProtoMIL similarity, so the overlap below is a property of this pool, not a prevalence on the full test set. Space-GM, CytoCommunity, and SHAP are scored later on this frozen list. They do not draw their own pools.

## 2. Real spatial motif scoring

Done. On each \(w_i\in\mathcal{U}\), \(r_{i,m}\) is the existing `score_used` of motif \(m\). The pre-cut label \(y_w\) is not the set used here, because that cut was fit outside \(\mathcal{U}\) and would not give a 20% positive set inside the pool.

## 3. Best-in-\(K\) overlap

### Prototype score

For ProtoMIL, the score of window \(i\) on positive prototype \(k\) is the similarity already defined in the model,

$$
h_{i,k}=\max_{z\in Z_{x_i}} g(z,p_k),\qquad k\in P^1.
$$

\(h_{i,k}\) is not the attention weight \(a_i\). One \(a_i\) is shared by every prototype of that window, so thresholding \(a_i\) would make every \(\mathcal{P}_k\) the same set. It is also not the scalar \(s_i=a_i\, h_i^{\mathsf T}(w_1-w_0)\) used for the existing AUROC: that scalar mixes all prototypes.

### Two sets

Both thresholds are the 80th percentile **inside** \(\mathcal{U}\). With \(|\mathcal{U}|=150\), each set then has about 30 windows. The top-10 list used to build the pool is not the set itself.

$$
\gamma_k=Q_{0.8}\{h_{i,k}:w_i\in\mathcal{U}\},
\qquad
\tau_m=Q_{0.8}\{r_{i,m}:w_i\in\mathcal{U}\}.
$$

$$
\mathcal{P}_k=\{w_i\in\mathcal{U}:h_{i,k}\ge\gamma_k\},
\qquad
\mathcal{S}_m=\{w_i\in\mathcal{U}:r_{i,m}\ge\tau_m\}.
$$

\(\mathcal{P}_k\) is the set of windows whose similarity to prototype \(k\) is in the top 20% of the pool. It is not a motif. \(\mathcal{S}_m\) is the set of windows whose true motif score is in the top 20%. A window may fall in more than one \(\mathcal{P}_k\) and more than one \(\mathcal{S}_m\). Ties at the percentile are assigned by `window_id` so that each set has size \(\lfloor 0.2\,N_s\rfloor\).

### Overlap

$$
O_{k,m}
=
\frac{\lvert\mathcal{P}_k\cap\mathcal{S}_m\rvert}{\lvert\mathcal{P}_k\cup\mathcal{S}_m\rvert}
=
\frac{\sum_{i=1}^{N_s}\mathbf{1}(h_{i,k}\ge\gamma_k)\,\mathbf{1}(r_{i,m}\ge\tau_m)}{\sum_{i=1}^{N_s}\mathbf{1}\big(h_{i,k}\ge\gamma_k\ \mathrm{or}\ r_{i,m}\ge\tau_m\big)}.
$$

\(O\) is a \(K\times M\) matrix, \(K=5\), with one row per positive prototype of **one** trained model. The model trained on motif \(m^\star\) has an on-target column \(m^\star\) and off-target columns \(m\neq m^\star\). The region label \(Y_r\) of that model is a function of motif \(m^\star\), and \(y_w\) never enters the loss. A high on-target entry restates supervised localisation. Cross-motif entries are the crossing measurement.

For two independent subsets of size \(n=0.2\,N_s\),

$$
\frac{\mathbb{E}\lvert A\cap B\rvert}{\mathbb{E}\lvert A\cup B\rvert}
=
\frac{n/N_s}{2-n/N_s}
=
\frac{1}{9}\approx 0.11.
$$

An entry near \(0.11\) matches this size-matched chance level. It is not read as capture.

### Best match

$$
\operatorname{BestMatch}(m)=\max_{k\in P^1} O_{k,m},
\qquad
k^\star(m)=\arg\max_{k\in P^1} O_{k,m}.
$$

The null keeps every \(\mathcal{S}_m\) fixed and permutes prototype scores **by region**: whole regions exchange their \((h_{i,1},\ldots,h_{i,K})\) blocks, the top 20% sets are rebuilt, and \(\operatorname{BestMatch}(m)\) is recomputed. Using the maximum inside each permutation is required, because the reported statistic is itself a maximum. With \(R=1000\),

$$
p_m=\frac{1+\#\{r:\operatorname{BestMatch}^{(r)}(m)\ge\operatorname{BestMatch}(m)\}}{1+R}.
$$

Capture of motif \(m\) means \(p_m<0.05\). Across the \(M\) motifs of a dataset, report Benjamini–Hochberg adjusted \(q_m\) as well. The window-iid shuffle is not used: windows from the same region are dependent.

The heatmap is drawn after these values are fixed. Rows may be reordered for display. A diagonal appears only when the \(k^\star(m)\) are all different. Several motifs selecting the same prototype is a crossing result, not a failure to sort the rows.

### Spearman, same windows

On \(\mathcal{U}\), also report

$$
\rho_{k,m}=\operatorname{Spearman}(h_{\cdot,k},\, r_{\cdot,m}).
$$

This does not replace \(O_{k,m}\). The rank correlation uses the whole pool; Jaccard uses only the two top-20% sets.

### Other methods, same \(\mathcal{U}\) and the same 20% rule

Each method supplies its own non-negative window–community score \(c_{i,k}\). Then \(\gamma_k=Q_{0.8}(c_{\cdot,k})\) and \(\mathcal{P}_k\) is defined as above. \(\mathcal{S}_m\) stays identical, so the matrices are comparable.

* **CytoCommunity.** Use the soft community probability as \(c_{i,k}\). The supervised run is still in progress, so this block waits for out-of-fold probabilities. Its community count need not equal 5; \(\operatorname{BestMatch}\) takes the max over the communities that model actually has.
* **Space-GM.** A K-means or Leiden label is a hard partition, so those sets do not have size \(0.2\,N_s\). Do not enter a hard partition into the same heatmap as top-20% sets. If a soft assignment exists, use that and the 20% rule.
* **SHAP.** Cluster the per-window SHAP vectors on \(\mathcal{U}\), then use the soft responsibility as \(c_{i,k}\). Lasso yields one coefficient vector per fitted model, not a vector \(\phi_i\) per window, so Lasso is not clustered here. The existing Lasso result remains the feature-ranking evaluation.

## 4. Prototype crossing

Use one row of \(O\), the positive prototypes of a single model. If \(\sum_{m=1}^{M} O_{k,m}=0\), prototype \(k\) matches no motif: leave its entropy missing and set its purity to 0. Otherwise let

$$
\tilde O_{k,m}=\frac{O_{k,m}}{\sum_{m'=1}^{M} O_{k,m'}},
\qquad
\sum_{m=1}^{M}\tilde O_{k,m}=1.
$$

Do not put a stabilizer \(\epsilon\) in that denominator. It would make \(\tilde O_{k,\cdot}\) sum to less than 1, and the quantity below would no longer be a Shannon entropy. For \(M\ge 2\), with the convention \(0\log 0=0\) and the same base in both logarithms,

$$
H_{\mathrm{proto}}(k)
=
-\frac{1}{\log M}\sum_{m=1}^{M}\tilde O_{k,m}\log\tilde O_{k,m}
\in[0,1].
$$

\(H_{\mathrm{proto}}(k)=0\) means the overlap mass of prototype \(k\) sits on one motif. \(H_{\mathrm{proto}}(k)=1\) means it is spread evenly over all \(M\) motifs. For \(M=1\) the denominator \(\log M\) is zero, so TNBC has no \(H_{\mathrm{proto}}\).

$$
\operatorname{Purity}(k)=\max_{1\le m\le M}\tilde O_{k,m}.
$$

Purity is the largest entry of the same normalized row. It is not a second experiment. Report the mean of \(H_{\mathrm{proto}}\) and of purity over the \(K=5\) positive prototypes, separately for the spatial columns and for the full column set. Also list every motif whose \(k^\star(m)\) lands on the same prototype: that shared index is the crossing the heatmap is meant to show.
