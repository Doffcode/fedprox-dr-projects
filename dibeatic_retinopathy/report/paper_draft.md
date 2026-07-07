# Federated Learning for Diabetic Retinopathy Grading in Indian Hospitals: An Empirical Study of FedProx Under Heterogeneous Regimes

---

# Section I: Introduction

Diabetic Retinopathy (DR) presents a critical public health challenge in India, where the prevalence of diabetes mellitus has risen to epidemic proportions. Early screening and accurate grading of DR are vital to preventing irreversible vision loss. While deep learning models have shown high diagnostic accuracy in grading DR from fundus images, training these models requires large, diverse datasets compiled across multiple clinical institutions. However, direct central aggregation of clinical data is increasingly infeasible. In the Indian context, the enactment of the Digital Personal Data Protection (DPDP) Act in 2023 enforces stringent constraints on data sharing, requiring hospitals to maintain strict patient data localization.

Federated Learning (FL) has emerged as a promising paradigm to address these privacy barriers by allowing collaborative model training across decentralized hospital sites without sharing raw patient data. Standard Federated Averaging (FedAvg) aggregates local updates to train a global model. However, clinical environments in India exhibit severe statistical heterogeneity (non-IID data) due to varying patient demographics, imaging equipment, and clinical specialties across regional hospitals. FedProx addresses this issue by introducing a proximal regularization term ($\mu$) that constrains local client updates to prevent model drift. 

Despite its widespread theoretical adoption, a critical gap remains: the literature has not systematically characterized the exact boundaries under which FedProx's proximal term improves or degrades model performance compared to standard FedAvg. In practice, clinical practitioners lack empirical guidelines on when to tune or disable this regularization based on local data distributions.

In this work, we conduct a controlled empirical study using the MedMNIST v2 RetinaMNIST benchmark to map these boundaries under varying Dirichlet distribution concentration parameters ($\alpha$). Our key contributions are:

* **Discovery of a Performance Phase Transition:** We identify a clear phase transition in FedProx's regularizer effectiveness. Under extreme to severe statistical heterogeneity ($\alpha \le 0.1$), the proximal term degrades final accuracy by up to $2.50\%$, whereas under moderate to low heterogeneity ($\alpha \ge 0.3$), it provides accuracy improvements of up to $+4.58\%$ over FedAvg.
* **Quantification of Fairness and Robustness Gains:** We demonstrate that under severe heterogeneity ($\alpha=0.1$), a representative FedProx configuration ($\mu=0.1$) acts as a fairness equalizer, reducing local client accuracy standard deviation by $0.0793$ and increasing the worst-performing client's accuracy by $+27.69\%$ relative to FedAvg.
* **Empirical Volatility Analysis:** We show that extreme data volume imbalance causes severe optimization instability, doubling the round-to-round global model accuracy variance ($2.03\times$ increase) when comparing extreme non-IID partitions to moderate cases.

The remainder of this paper is organized as follows: Section II reviews related work; Section III outlines the experimental methodology and dataset partitions; Section IV presents our empirical results and findings; and Section V discusses future work and concludes the paper.

---

# Section II: Related Work

### Federated Learning Optimization Algorithms
The landscape of optimization in federated learning is defined by the struggle to balance communication efficiency with robustness against client drift. Foundational approaches such as FedAvg (McMahan et al., 2017) rely on periodic local updates followed by centralized model parameter averaging. However, when local client data is highly heterogeneous, FedAvg suffers from client drift, where local models optimize towards their respective local minima, diverging from the global objective. To alleviate this, regularized algorithms like FedProx (Li et al., 2020) append a proximal penalty to restrict local update deviation, while SCAFFOLD (Karimireddy et al., 2020) introduces control variates to estimate and correct the drift direction dynamically.

### Federated Learning in Medical Imaging
Medical imaging applications, particularly Diabetic Retinopathy (DR) detection, are ideal candidates for cross-silo federated learning due to the highly private and distributed nature of patient fundus photographs (MDPI, 2022; PeerJ CS, 2024). Clinically, collaborative learning is essential because individual hospitals often lack the sample diversity required to train robust deep neural networks capable of grading all five severity stages of DR. Implementing federated models in healthcare environments allows regional and under-resourced hospitals (ArXiv, 2024) to benefit from shared diagnostic knowledge without compromising patient data confidentiality or violating strict compliance frameworks like India's DPDP Act 2023.

### Non-IID Dataset Benchmarking
To benchmark federated algorithms under realistic settings, researchers must simulate non-identically distributed (non-IID) data distributions. Dirichlet partitioning, popularized by Hsu et al. (2019), has become the standard mathematical tool for allocating dataset indices across clients using a concentration parameter $\alpha$, where smaller values signify extreme statistical skewness. Systematic evaluations (Li et al., 2022) have shown that the effectiveness of data regularization and optimization stabilization techniques varies dramatically across different levels of non-IID skew, highlighting the critical need for fine-grained empirical studies to understand performance transition points.

### Reference Literature Summary
Below is a summary of the key contributions from the literature analyzed in this study:

* **McMahan et al. (2017) [FedAvg]:** Introduced Federated Averaging (FedAvg), the foundational decentralized learning algorithm that aggregates local client updates weighted by their dataset size.
* **Li et al. (2020) [FedProx]:** Introduced FedProx, which adds a proximal regularization term ($\mu$) to the local objective to bound client drift under statistical heterogeneity and allow partial client work.
* **Karimireddy et al. (2020) [SCAFFOLD]:** Introduced the SCAFFOLD algorithm, which utilizes client and global control variates to correct client drift (variance reduction) during local optimization.
* **Hsu et al. (2019) [Dirichlet Partitioning]:** Proposed modeling statistical heterogeneity (non-IID data distribution) in federated settings by partitioning dataset indices across clients using a Dirichlet distribution.
* **Li et al. (2022) [Non-IID Survey]:** Provided a comprehensive survey and systematic benchmarking of federated learning algorithms under diverse, simulated non-IID settings.
* **MDPI Review (2022) [FL in DR]:** Reviewed applications, privacy benefits, and challenges of implementing federated learning architectures specifically for collaborative Diabetic Retinopathy diagnostic models.
* **ArXiv (2024) [FL DR Under-Resourced]:** Investigated cross-silo federated learning for diabetic retinopathy detection, focusing on performance in under-resourced or low-sample clinical institutions.
* **Bhulakshmi et al. (2024) [Personalized FL]:** Developed personalized federated learning strategies to diagnose diabetic retinopathy while adapting to site-specific class imbalances and demographic shifts.

---

# Section III: Methodology

## 1. Network Architecture (RetinaCNN)
To classify the 5 grades of Diabetic Retinopathy (DR) on the $28\times 28$ pixel images of the RetinaMNIST dataset, we design **RetinaCNN**, a customized Convolutional Neural Network. The architecture is optimized for low-resolution medical image analysis, striking a balance between capacity and computational efficiency to prevent overfitting on decentralized client silos.

The feature extraction backbone consists of three sequential convolutional blocks:
1. **Block 1:** Conv2d ($3 \rightarrow 16$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(16) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces spatial dimensions from $28\times28$ to $14\times14$.
2. **Block 2:** Conv2d ($16 \rightarrow 32$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(32) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces dimensions from $14\times14$ to $7\times7$.
3. **Block 3:** Conv2d ($32 \rightarrow 64$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(64) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces dimensions from $7\times7$ to $3\times3$.

The classifier head processes the flattened feature representation:
$$\text{Flatten}(64 \times 3 \times 3) \rightarrow \text{Linear}(576 \rightarrow 128) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(p=0.3) \rightarrow \text{Linear}(128 \rightarrow 5)$$
The output logits correspond to the 5 progressive stages of DR severity: No DR (0), Mild DR (1), Moderate DR (2), Severe DR (3), and Proliferative DR (4).

## 2. Statistical Data Heterogeneity Modeling
To simulate realistic, statistically heterogeneous clinical partitions across hospital clients, we utilize a **Dirichlet partitioner** (Hsu et al., 2019). This method allows us to model varying degrees of label skew while ensuring that no data samples are lost or shared between institutions.

Let $N$ denote the training dataset, and let $K$ be the number of clients (hospitals). For each DR grade class $c \in \{0, 1, 2, 3, 4\}$, we sample a label proportion vector $q_c$ from a Dirichlet distribution parameterized by a concentration parameter $\alpha$:
$$q_c \sim \text{Dirichlet}(\alpha \cdot \mathbf{1}_K)$$
where $\mathbf{1}_K$ is a vector of ones of length $K$. The component $q_{c, k}$ denotes the proportion of samples of class $c$ allocated to client $k$.
* A **lower concentration parameter** ($\alpha = 0.05$ or $0.1$) generates extreme imbalances, leaving some clients with zero samples for certain classes, simulating specialized clinical subsets.
* A **higher concentration parameter** ($\alpha = 1.0$) distributes classes nearly uniformly, representing homogeneous distributions (near-IID).

## 3. FedProx Optimization and Loss Function
Under statistical heterogeneity, local optimization models deviate significantly from the global objective. **FedProx** (Li et al., 2020) addresses this by regularizing the local objective function with an $L_2$ proximity penalty that restricts local update drift.

At communication round $t$, the global model parameter set $w^t$ is broadcast to the active clients. Each client $k$ optimizes a regularized local loss function:
$$L_k(w; w^t) = F_k(w) + \frac{\mu}{2} \| w - w^t \|_2^2$$
where:
* $F_k(w) = \frac{1}{|n_k|} \sum_{i \in \mathcal{P}_k} \ell(f(x_i; w), y_i)$ is the local empirical cross-entropy loss over client $k$'s private partition $\mathcal{P}_k$.
* $w$ denotes the trainable parameter set of the local model.
* $\| w - w^t \|_2^2$ is the $L_2$ norm weight drift penalty constraining the local model to remain close to the global parameter state $w^t$.
* $\mu \ge 0$ is the proximal regularization parameter. When $\mu = 0.0$, the formulation mathematically reduces to standard **FedAvg**.

Following local training, clients upload their updated weights $w_k^{t+1}$ to the central coordinator. The server aggregates the weights using sample-weighted averaging:
$$w^{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} w_k^{t+1}$$
where $n_k$ is the sample size of client $k$ and $N = \sum_k n_k$ is the total dataset size.

## 4. Experimental Configuration
The study is structured as a controlled parameter sweep to evaluate the interaction of $\alpha$ and $\mu$. The experimental parameters are configured as follows:

* **Federated Topology:** $K = 5$ hospital client nodes.
* **Communication Rounds:** $T = 15$ global rounds.
* **Local Optimization:** $E = 3$ local epochs per round.
* **Optimizer Setup:** Stochastic Gradient Descent (SGD) with learning rate $\eta = 0.01$, momentum $= 0.9$, and batch size $= 32$.
* **Evaluation Protocol:** After each aggregation round, the global model is evaluated on a shared, centralized test partition containing $400$ samples to compute global accuracy and loss.
* **Sweep Grid:**
  * Dirichlet concentration parameter $\alpha \in \{0.05, 0.1, 0.3, 1.0\}$
  * Regularizer parameter $\mu \in \{0.0, 0.01, 0.1, 1.0\}$ (Note: $\mu=0.0$ for FedAvg; $\mu > 0$ for FedProx)
  * Random seed initializations $\in \{42, 123, 777\}$ to verify statistical reproducibility.

---

# Section IV: Empirical Results

In this section, we present the empirical results of our controlled hyperparameter sweep. We analyze these results along three major dimensions: the performance phase transition of the proximal regularization term, the client fairness parity improvements, and the convergence volatility under statistical skew.

## 1. Performance Phase Transition of Proximal Regularization
We observe a distinct performance phase transition in the effectiveness of FedProx's proximal regularization term ($\mu$) compared to standard FedAvg ($\mu = 0.0$), depending on the level of label heterogeneity ($\alpha$). This transition is visualized via the final test accuracy heatmap in Figure 2 and the accuracy delta analysis in Figure 4.

* **Severe Heterogeneity ($\alpha \le 0.10$):** Under extreme class skew, the addition of the proximal regularizer degrades performance. Specifically, at $\alpha = 0.05$, FedProx yields a final test accuracy of $0.4575$, compared to $0.4750$ for FedAvg, resulting in a performance degradation of $\Delta = -0.0175$ ($-1.75\%$). At $\alpha = 0.10$, the performance gap widens further, with FedProx achieving $0.4100$ against FedAvg's $0.4350$ ($\Delta = -0.0250$, or $-2.50\%$). Under these severe statistical skew regimes, constraining local parameters to stay near the global model restricts the clients' capability to learn useful representations from their highly specialized local partitions, hindering global convergence.
* **Moderate to Low Heterogeneity ($\alpha \ge 0.30$):** In contrast, when label distributions are more uniform across clients, the proximal constraint successfully stabilizes optimization and prevents client drift. At $\alpha = 0.30$, FedProx reaches a final accuracy of $0.5150$, whereas FedAvg achieves only $0.4692$, demonstrating a significant improvement of $\Delta = +0.0458$ ($+4.58\%$). Similarly, under near-homogeneous distributions ($\alpha = 1.00$), FedProx outperforms FedAvg by achieving $0.5150$ versus $0.4933$ ($\Delta = +0.0217$, or $+2.17\%$). 

This boundary marks a clear phase transition (as highlighted in Figure 4): below $\alpha = 0.30$, the proximal constraint actively harms the global objective, whereas at and above $\alpha = 0.30$, it consistently yields accuracy gains.

## 2. Fairness and Local Diagnostic Parity
Beyond global accuracy, we evaluate the impact of FedProx on client-level diagnostic fairness. We study a representative FedProx configuration ($\mu = 0.1$) against FedAvg under severe statistical skew ($\alpha = 0.1$). Figure 3 compares the client-to-client accuracy standard deviation and the worst-performing client's accuracy across different $\alpha$ values.

* **Client Accuracy Variance:** At $\alpha = 0.1$, standard FedAvg leads to highly disparate clinical diagnostic quality across sites, exhibiting a standard deviation of $0.2242$ in final local accuracies. The regularized FedProx configuration ($\mu = 0.1$) acts as a fairness equalizer, reducing this standard deviation by $0.0793$ down to $0.1449$.
* **Worst-Client Accuracy:** Under FedAvg, the worst-performing hospital site experiences a diagnostic accuracy of just $31.28\%$. Introducing the proximal term ($\mu = 0.1$) increases this worst-case accuracy to $58.97\%$, representing a substantial relative increase of $+27.69\%$. 

These results show that FedProx prevents the global model from over-indexing on clients with larger or easier-to-classify local datasets, thereby establishing critical equity and robustness in a clinical hospital network.

## 3. Convergence Volatility and Client Data Volume Skew
To investigate the optimization dynamics, we track global model accuracy across communication rounds. Figure 1 displays the convergence curves for varying levels of statistical skew, and Figure 5 documents the underlying client sample sizes and volume imbalances.

Under extreme heterogeneity ($\alpha = 0.05$), we observe high optimization instability and erratic round-to-round behavior when a strong proximal regularization ($\mu = 1.0$) is applied. We quantify this by measuring the round-to-round variance of the global model accuracy during the training process:
* **Extreme Heterogeneity ($\alpha = 0.05$):** The global model accuracy round-to-round variance is $0.005966$.
* **Moderate Heterogeneity ($\alpha = 0.30$):** The round-to-round variance drops to $0.002933$.

This represents a $2.03\times$ increase in convergence volatility under extreme statistical skewness. The physical mechanism behind this volatility is highlighted by the sample size distribution in Figure 5, which illustrates the severe sample volume imbalances among clients under small $\alpha$. When combined with a heavy proximal penalty ($\mu = 1.0$), these volume imbalances trigger severe local gradient conflicts, forcing the global model to oscillate during aggregation.

---

# Section V: Discussion and Conclusion

## 1. Physical Intuition of the Phase Transition
The observed performance phase transition (Figure 4) stems from the conflicting optimization forces between local adaptation and global regularization.
* **Under Extreme Heterogeneity ($\alpha \le 0.10$):** The data partitions across hospital clients are almost completely disjoint (Figure 5). Each site holds highly specialized subsets of classes (e.g., only mild or proliferative cases). A strong proximal regularizer ($\mu$) acts as an artificial barrier; by penalizing deviation from a centralized global state that has not yet learned generalized representations, it prevents local clients from updating their feature extractors to model their unique local distributions. Consequently, the local models remain underfit, degrading the aggregated global accuracy.
* **Under Moderate Heterogeneity ($\alpha \ge 0.30$):** The client partitions have significant class overlap. The local updates represent noisy gradient steps of a shared global target rather than orthogonal tasks. Here, the proximal regularizer acts as a stabilizer, preventing client models from wandering into divergent local minima (client drift). By restricting updates to a local trust region around the global parameters, it accelerates convergence and improves accuracy.

## 2. Study Limitations
We identify two primary limitations in our empirical study:
1. **Network Capacity Constraints:** To facilitate a fast and reproducible hyperparameter sweep, we evaluated a custom low-parameter convolutional architecture (RetinaCNN) on $28 \times 28$ RetinaMNIST images. This setup may not capture the optimization dynamics of large-scale pre-trained backbones (e.g., ResNet, ViT) or high-resolution clinical images.
2. **Synthetic Skew Simulation:** Although the Dirichlet partitioner is standard in federated learning literature, it remains a synthetic approximation. Real clinical domains exhibit complex natural covariate shift (demographics, scanner models) that are not fully captured by class proportion sampling.

## 3. Future Directions
To overcome these limitations, future research will explore two avenues:
1. **Adaptive Regularization:** Rather than using a static global $\mu$, we propose an adaptive mechanism that dynamically adjusts $\mu$ per client and per communication round based on local gradient divergence or class distribution alignment.
2. **Variance Reduction:** As part of Phase 2, we will integrate and evaluate SCAFFOLD, employing control variates to estimate and correct gradient drift dynamically, helping mitigate the round-to-round volatility observed in Figure 1.

## 4. Conclusion
In conclusion, this empirical study characterizes the boundaries of proximal regularization in federated diabetic retinopathy grading. We demonstrate that while FedProx stabilizes convergence under moderate heterogeneity, it degrades global performance under extreme class skew. Crucially, we show that regularization acts as a clinical fairness equalizer, boosting the worst-performing client's accuracy by $+27.69\%$ and reducing inter-client variance. These findings provide critical guidelines for clinical FL deployments, suggesting that static regularizers must be carefully calibrated against site-specific class imbalances to balance global diagnostic accuracy and local clinical equity.
