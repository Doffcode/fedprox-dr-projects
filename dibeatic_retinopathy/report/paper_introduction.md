# Introduction

Diabetic Retinopathy (DR) presents a critical public health challenge in India, where the prevalence of diabetes mellitus has risen to epidemic proportions. Early screening and accurate grading of DR are vital to preventing irreversible vision loss. While deep learning models have shown high diagnostic accuracy in grading DR from fundus images, training these models requires large, diverse datasets compiled across multiple clinical institutions. However, direct central aggregation of clinical data is increasingly infeasible. In the Indian context, the enactment of the Digital Personal Data Protection (DPDP) Act in 2023 enforces stringent constraints on data sharing, requiring hospitals to maintain strict patient data localization.

Federated Learning (FL) has emerged as a promising paradigm to address these privacy barriers by allowing collaborative model training across decentralized hospital sites without sharing raw patient data. Standard Federated Averaging (FedAvg) aggregates local updates to train a global model. However, clinical environments in India exhibit severe statistical heterogeneity (non-IID data) due to varying patient demographics, imaging equipment, and clinical specialties across regional hospitals. FedProx addresses this issue by introducing a proximal regularization term ($\mu$) that constrains local client updates to prevent model drift. 

Despite its widespread theoretical adoption, a critical gap remains: the literature has not systematically characterized the exact boundaries under which FedProx's proximal term improves or degrades model performance compared to standard FedAvg. In practice, clinical practitioners lack empirical guidelines on when to tune or disable this regularization based on local data distributions.

In this work, we conduct a controlled empirical study using the MedMNIST v2 RetinaMNIST benchmark to map these boundaries under varying Dirichlet distribution concentration parameters ($\alpha$). Our key contributions are:

* **Discovery of a Performance Phase Transition:** We identify a clear phase transition in FedProx's regularizer effectiveness. Under extreme to severe statistical heterogeneity ($\alpha \le 0.1$), the proximal term degrades final accuracy by up to $2.50\%$, whereas under moderate to low heterogeneity ($\alpha \ge 0.3$), it provides accuracy improvements of up to $+4.58\%$ over FedAvg.
* **Quantification of Fairness and Robustness Gains:** We demonstrate that under severe heterogeneity ($\alpha=0.1$), a representative FedProx configuration ($\mu=0.1$) acts as a fairness equalizer, reducing local client accuracy standard deviation by $0.0793$ and increasing the worst-performing client's accuracy by $+27.69\%$ relative to FedAvg.
* **Empirical Volatility Analysis:** We show that extreme data volume imbalance causes severe optimization instability, doubling the round-to-round global model accuracy variance ($2.03\times$ increase) when comparing extreme non-IID partitions to moderate cases.

---

## Related Work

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

The remainder of this paper is organized as follows: Section II reviews related work; Section III outlines the experimental methodology and dataset partitions; Section IV presents our empirical results and statistical findings; and Section V discusses future work and concludes the paper.
