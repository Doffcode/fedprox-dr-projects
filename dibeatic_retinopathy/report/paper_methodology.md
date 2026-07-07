# Methodology

This section outlines the neural network architecture, the statistical partitioning strategy used to simulate varying non-IID regimes, the optimization framework, and the experimental configuration of our study.

---

## 1. Network Architecture (RetinaCNN)
To classify the 5 grades of Diabetic Retinopathy (DR) on the $28\times 28$ pixel images of the RetinaMNIST dataset, we design **RetinaCNN**, a customized Convolutional Neural Network. The architecture is optimized for low-resolution medical image analysis, striking a balance between capacity and computational efficiency to prevent overfitting on decentralized client silos.

The feature extraction backbone consists of three sequential convolutional blocks:
1. **Block 1:** Conv2d ($3 \rightarrow 16$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(16) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces spatial dimensions from $28\times28$ to $14\times14$.
2. **Block 2:** Conv2d ($16 \rightarrow 32$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(32) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces dimensions from $14\times14$ to $7\times7$.
3. **Block 3:** Conv2d ($32 \rightarrow 64$ channels, $3\times3$ kernel, padding=1) $\rightarrow$ BatchNorm2d(64) $\rightarrow$ ReLU activation $\rightarrow$ MaxPool2d ($2\times2$ kernel, stride=2). This reduces dimensions from $7\times7$ to $3\times3$.

The classifier head processes the flattened feature representation:
$$\text{Flatten}(64 \times 3 \times 3) \rightarrow \text{Linear}(576 \rightarrow 128) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(p=0.3) \rightarrow \text{Linear}(128 \rightarrow 5)$$
The output logits correspond to the 5 progressive stages of DR severity: No DR (0), Mild DR (1), Moderate DR (2), Severe DR (3), and Proliferative DR (4).

---

## 2. Statistical Data Heterogeneity Modeling
To simulate realistic, statistically heterogeneous clinical partitions across hospital clients, we utilize a **Dirichlet partitioner** (Hsu et al., 2019). This method allows us to model varying degrees of label skew while ensuring that no data samples are lost or shared between institutions.

Let $N$ denote the training dataset, and let $K$ be the number of clients (hospitals). For each DR grade class $c \in \{0, 1, 2, 3, 4\}$, we sample a label proportion vector $q_c$ from a Dirichlet distribution parameterized by a concentration parameter $\alpha$:
$$q_c \sim \text{Dirichlet}(\alpha \cdot \mathbf{1}_K)$$
where $\mathbf{1}_K$ is a vector of ones of length $K$. The component $q_{c, k}$ denotes the proportion of samples of class $c$ allocated to client $k$.
* A **lower concentration parameter** ($\alpha = 0.05$ or $0.1$) generates extreme imbalances, leaving some clients with zero samples for certain classes, simulating specialized clinical subsets.
* A **higher concentration parameter** ($\alpha = 1.0$) distributes classes nearly uniformly, representing homogeneous distributions (near-IID).

---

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

---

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
