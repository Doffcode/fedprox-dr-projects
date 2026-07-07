# Deep Knowledge Transfer & Migration Blueprint
## Federated Learning under Heterogeneous Regimes for Diabetic Retinopathy Grading

---

## Executive Summary
This document serves as a comprehensive project transfer guide and migration blueprint for the **FedProx Research Project** developed at **NIT Tiruchirappalli, India**. It details the clinical motivation, mathematical formulation, PyTorch codebase architecture, phase 1 empirical results, and a step-by-step technical roadmap to transition from the current benchmark (**RetinaMNIST**) to large-scale, high-resolution datasets (e.g., **APTOS 2019, EyePACS, IDRiD**) using deep backbones (e.g., **ResNet, EfficientNet, Vision Transformers**).

---

## Part 1: Project Context & Scope

### 1.1 The Research Philosophy
The project was restructured from a standard software engineering implementation (a FastAPI + WebSockets dashboard) to a systematic research study. The rationale is:
> **"The implementation is just the vehicle. The FINDING is what gets published."**

To optimize for publishable output, the project follows a three-layered structure:
*   **Layer 1 (Current):** Systematic empirical study of FedProx boundary conditions $\rightarrow$ Target: **FL-NeurIPS/MICCAI Workshop**.
*   **Layer 2 (Planned):** Novel adaptive algorithm based on Phase 1 findings $\rightarrow$ Target: **Core ML/Medical Imaging Conference**.
*   **Layer 3 (Planned):** Complete validation with thorough ablation studies $\rightarrow$ Target: **IEEE/ACM Journal**.

### 1.2 Hardware & Environment Context
*   **Workstation:** Local Ubuntu machine with an **NVIDIA RTX A2000 12GB GPU**.
*   **Cloud:** Google Colab free tier (used for lightweight prototype validation).
*   **CUDA Driver Limitation:** The local machine's NVIDIA driver (version 12.0.20) was outdated relative to the PyTorch build, necessitating CPU execution during Phase 1. CPU execution completed the 60-run sweep in ~9 minutes due to the lightweight nature of the RetinaCNN model. **For larger projects, updating the NVIDIA driver is mandatory to support CUDA-accelerated deep backbone training.**

---

## Part 2: Clinical Problem & Privacy Constraints

### 2.1 Diabetic Retinopathy (DR) in India
*   **Scale:** India is home to approximately **101 million diabetics** (the largest absolute diabetic population globally).
*   **Impact:** DR is the leading cause of preventable blindness. Over **50–70% of cases** remain undetected due to a lack of trained ophthalmologists in rural areas.
*   **Solution:** Automated AI classifiers using fundus photographs can act as scalable screening mechanisms.

### 2.2 The Privacy Wall (Why Federated Learning?)
Hospitals cannot centralize patient data due to regional variations, clinical competition, and legal mandates (such as **India's Digital Personal Data Protection (DPDP) Act 2023** and equivalent global HIPAA regulations).
*   **Statistical Variance:** A rural clinic in Bihar may see mostly Grade 0–1 (No/Mild DR) cases, whereas a tertiary referral hospital in Mumbai will see mostly Grade 3–4 (Severe/Proliferative DR) cases.
*   **Solution:** Federated Learning resolves this. Rather than consolidating data, the global model parameters travel between client sites. Each site performs local training and shares only model weights with a central server, ensuring patient data remains local.

---

## Part 3: Algorithmic Foundations

### 3.1 Federated Averaging (FedAvg)
Introduced by McMahan et al. (2017), FedAvg aggregates local updates by computing a sample-weighted average:
$$w^{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} w_k^{t+1}$$
Under non-IID conditions, local client updates optimize towards local minima, causing **client drift**. During averaging, these diverged weights cancel each other out, degrading global model convergence and accuracy.

### 3.2 Federated Proximal (FedProx)
Introduced by Li et al. (2020), FedProx adds a proximal regularization term to each client's local loss function to penalize updates that deviate significantly from the global model $w^t$:
$$L_k(w; w^t) = F_k(w) + \frac{\mu}{2} \| w - w^t \|_2^2$$
*   **$\mu$ (regularization strength):** Controls how tightly the local model is tethered to the global checkpoints.
    *   $\mu = 0.0$ $\rightarrow$ Identical to FedAvg.
    *   $\mu = 0.01$ $\rightarrow$ Loose regularization.
    *   $\mu = 0.1$ $\rightarrow$ Moderate regularization (often optimal).
    *   $\mu = 1.0$ $\rightarrow$ Tight regularization (restricts client learning).

### 3.3 Dirichlet Partitioning for Non-IID Skew
Statistical heterogeneity is synthetically simulated using a Dirichlet distribution over label distributions (Hsu et al., 2019):
$$q_c \sim \text{Dirichlet}(\alpha \cdot \mathbf{1}_K)$$
Where $\alpha$ determines label concentration across $K$ clients:
*   **$\alpha = 0.05$:** Extreme non-IID skew (clients hold only 1–2 classes).
*   **$\alpha = 0.1$:** Severe non-IID skew.
*   **$\alpha = 0.3$:** Moderate, clinically realistic non-IID skew (typical for Indian hospitals).
*   **$\alpha = 1.0$:** Mild skew, approaching an IID distribution.

---

## Part 4: Code Architecture & Implementation Details

The current codebase is implemented as three Jupyter Notebooks. It operates via a manual federated loop to avoid Ray-runtime instabilities on Google Colab.

### 4.1 Model Architecture (RetinaCNN)
A custom, lightweight convolutional network containing $\sim 60,000$ parameters, optimized for CPU training on $28\times28\times3$ input images:

```
Input (3, 28, 28)
  │
  ├── Conv2d (3→16, 3x3, padding=1) + BatchNorm2d + ReLU + MaxPool2d (2x2) ──► (16, 14, 14)
  ├── Conv2d (16→32, 3x3, padding=1) + BatchNorm2d + ReLU + MaxPool2d (2x2) ─► (32, 7, 7)
  ├── Conv2d (32→64, 3x3, padding=1) + BatchNorm2d + ReLU + MaxPool2d (2x2) ─► (64, 3, 3)
  │
Flatten (576)
  │
  └── Linear (576→128) + ReLU + Dropout (p=0.3) ──► Linear (128→5) ──► Logits
```

### 4.2 Code Snippets & Implementation Details

#### BatchNorm Buffer Alignment Fix
BatchNorm layers contain non-trainable running buffers (`running_mean`, `running_var`) in PyTorch. The FedProx proximal regularization term must apply **only to trainable parameters**, not running buffers.

```python
# Align global weight tensors to trainable parameters
global_state_dict = dict(zip(model.state_dict().keys(), global_weights))
global_model_params = [
    torch.tensor(global_state_dict[name]).to(device)
    for name, _ in model.named_parameters()
]

# Loss calculation loop
ce_loss = criterion(output, batch_y)
prox_term = 0.0
for local_param, global_param in zip(model.parameters(), global_model_params):
    prox_term += torch.norm(local_param - global_param) ** 2

loss = ce_loss + (mu / 2) * prox_term
```

#### Label Squeezing & Flattening Fix
To prevent shape mismatch crashes under extreme class imbalances ($\alpha = 0.05$) when client mini-batches may drop to a single sample:
```python
# Squeeze creates a scalar tensor for single-sample batches, triggering crashes in loss functions.
# Flatten always guarantees a 1D tensor of shape [1].
batch_y = batch_y.flatten().long()
```

#### Manual Federated Learning Loop
The loop runs sequentially on a single machine, simulating multiple clients by loading and unloading partition weights:

```python
for round_num in range(1, num_rounds + 1):
    client_updates = []
    # 1. Capture global model state before client training loop
    global_weights = get_weights(global_model)
    
    # 2. Iterate sequentially over simulated clients
    for client_id in range(num_clients):
        loader = load_client_dataloader(alpha, client_id, batch_size)
        if loader is None:
            client_updates.append((global_weights, 0))
            continue
            
        local_model = RetinaCNN().to(device)
        set_weights(local_model, global_weights)
        
        local_weights, n_samples = train_fedprox(
            model=local_model, 
            dataloader=loader, 
            global_weights=global_weights,
            mu=mu, lr=lr, epochs=local_epochs, device=device
        )
        client_updates.append((local_weights, n_samples))
        del local_model
        
    # 3. Aggregate using sample-weighted FedAvg
    global_weights = fedavg_aggregate(client_updates)
    set_weights(global_model, global_weights)
    
    # 4. Evaluate global model on the shared test set
    global_acc, global_loss = evaluate_model(global_model, test_loader, device)
```

---

## Part 5: Empirical Results (Ground Truth Reference)

These values represent the validated experimental results. Do not modify or hallucinate alternative numbers.

```
                  Final Global Test Accuracy Heatmap
                  
        Alpha (α) ┌─────────────────────────
             1.00 │ 0.4933 │ 0.5100 │ 0.5150 │  ◄── Near-IID (FedProx helps)
             0.30 │ 0.4692 │ 0.4950 │ 0.5150 │  ◄── Moderate (FedProx helps)
             0.10 │ 0.4350 │ 0.4350 │ 0.4100 │  ◄── Severe (FedProx hurts)
             0.05 │ 0.4750 │ 0.4650 │ 0.4575 │  ◄── Extreme (FedProx hurts)
                  └─────────────────────────
                     0.00     0.10     1.00     (Regularizer Mu)
                    FedAvg  ◄──────► FedProx
```

### 5.1 Finding A: Performance Phase Transition
There is a performance crossover point between $\alpha = 0.1$ and $\alpha = 0.3$:
*   **$\alpha = 0.05$ (Extreme Non-IID):** FedProx ($\mu = 1.0$) accuracy is **0.4575** vs. FedAvg **0.4750** ($\Delta = -0.0175$, **hurts**).
*   **$\alpha = 0.10$ (Severe Non-IID):** FedProx ($\mu = 1.0$) accuracy is **0.4100** vs. FedAvg **0.4350** ($\Delta = -0.0250$, **hurts**).
*   **$\alpha = 0.30$ (Moderate Non-IID):** FedProx ($\mu = 1.0$) accuracy is **0.5150** vs. FedAvg **0.4692** ($\Delta = +0.0458$, **helps**).
*   **$\alpha = 1.00$ (Near-IID):** FedProx ($\mu = 1.0$) accuracy is **0.5150** vs. FedAvg **0.4933** ($\Delta = +0.0217$, **helps**).

**Takeaway:** Regularization restricts learning when local clients contain highly specialized class subsets, limiting their updates to an unrepresentative global starting point.

### 5.2 Finding B: Client Fairness Parity
Under severe heterogeneity ($\alpha = 0.1$), setting $\mu = 0.1$ improves client fairness without degrading global accuracy (which remains at **0.4350**):
*   **Client Accuracy Variance:** Standard deviation drops from **0.2242** (FedAvg) to **0.1449** (FedProx), representing a **35.4% improvement in fairness**.
*   **Worst-Client Accuracy:** Increases from **0.3128** (FedAvg) to **0.5897** (FedProx), representing a **+27.69% absolute (+88.5% relative) improvement**.

**Takeaway:** FedProx prevents the global model from over-indexing on well-represented clients, boosting performance for rural sites.

### 5.3 Finding C: Convergence Volatility
*   **Metric:** Round-to-round global accuracy variance.
*   **Extreme Heterogeneity ($\alpha = 0.05, \mu = 1.0$):** Variance is **0.005966**.
*   **Moderate Heterogeneity ($\alpha = 0.30, \mu = 1.0$):** Variance is **0.002933**.
*   **Ratio:** **2.03x higher instability** under extreme non-IID settings.

### 5.4 Finding D: Quantity Skew Confound
*   Under Dirichlet partitioning ($\alpha = 0.05$), sample counts are highly skewed: `[365, 84, 402, 65, 164]`.
*   The worst client by sample size (Client 3, 65 samples) achieved a counterintuitive **80.2% accuracy** under FedAvg.
*   **Explanation:** By chance, Client 3's small partition is highly homogeneous, artificially boosting local classification accuracy. Worst-client accuracy is therefore an insufficient proxy for fairness when quantity skew is present alongside label skew.

---

## Part 6: Summary of Phase 1 Notebooks

### 6.1 Notebook 1: Setup and Data Preparation (`01_setup_and_data.ipynb`)
*   Sets up directory structure under `BASE_DIR/data/retinamnist_partitions/`.
*   Downloads the **RetinaMNIST** dataset.
*   Partitions training data using the Dirichlet partitioner.
*   Applies validation checks (total samples conservation, disjoint client checks).
*   Saves the partitions as `.pt` tensor files.

### 6.2 Notebook 2: Experiment Sweep (`02_experiment_sweep.ipynb`)
*   Loads client partitions from disk.
*   Defines the custom model architecture and FedProx loss term.
*   Implements atomic checkpointing by writing to a temporary file (`completed.json.tmp`) and renaming it (`completed.json`) using `os.replace()`.
*   Logs summary results after each run to `experiment_summary.csv` and `round_metrics.csv`.

### 6.3 Notebook 3: Analysis and Plotting (`03_analysis_and_plots.ipynb`)
*   Loads results from CSVs.
*   Generates five figures (Matplotlib, Times New Roman, size 10 font, PDF/PNG outputs):
    *   *Figure 1:* Convergence curves (2x2 grid with shaded standard deviation bands).
    *   *Figure 2:* Accuracy heatmap.
    *   *Figure 3:* Fairness bar charts.
    *   *Figure 4:* Phase transition delta plot.
    *   *Figure 5:* Client sample size distribution.
*   Cell 8 computes exact statistics, acting as the reference for paper citations.

---

## Part 7: Migration Blueprint to Large-Scale Projects

This blueprint provides instructions to transition this research setup to larger, high-resolution datasets (such as **APTOS 2019** or **EyePACS**) and modern deep learning models.

```
                              MIGRATION FLOWCHART
                              
    [RetinaMNIST (28x28)] ─────────────► [APTOS 2019 / EyePACS (224x224 or 512x512)]
              │                                                │
   Custom CNN (~60K params)                        Deep Backbone (ResNet-50 / ViT)
              │                                                │
       (Local CPU Sweep)                               (Local CUDA / GPU Execution)
              │                                                │
    Manual Local Loop (OK)              Dynamic Dataloading & Mixed Precision Required
```

### 7.1 Dataset Selection
For a thesis or journal publication, evaluate one of the following high-resolution datasets:
1.  **APTOS 2019 (Kaggle):**
    *   **Details:** 3,662 high-resolution clinical fundus images.
    *   **Classes:** 5 classes (0-4 severity scale, identical classification task to RetinaMNIST).
    *   **Pro:** Moderate size, manageable training times on a single GPU.
2.  **EyePACS (Kaggle DR Detection):**
    *   **Details:** 88,702 images (train/test combined).
    *   **Classes:** 5 classes.
    *   **Pro:** Large-scale dataset suitable for testing generalization and model robustness.
3.  **IDRiD (Indian Diabetic Retinopathy Image Dataset):**
    *   **Details:** 516 clinical fundus images from an Indian eye clinic.
    *   **Classes:** 5 classes. Includes annotations for lesions (microaneurysms, hemorrhages).
    *   **Pro:** High medical validity and clinically relevant for local research.

### 7.2 Directory Organization
Structure the file system to keep datasets separate from experimental code:
```
/project_root/
  ├── data/
  │    ├── raw/
  │    │    ├── aptos_2019/           # Raw high-res JPEG images and train.csv
  │    │    └── eyepacs/              # Raw images and labels
  │    └── processed/
  │         └── partitions/           # Saved client indices (CSV/JSON paths, not serialized images)
  ├── src/
  │    ├── models.py                  # Backbone loaders (timm)
  │    ├── dataset.py                 # Custom Dataset class with transforms
  │    ├── client.py                  # Local training and evaluation loops
  │    └── server.py                  # Aggregation and coordination loops
  ├── run_sweep.py                    # Sweep orchestration script
  └── notebooks/                      # Exploratory and plotting notebooks
```

### 7.3 Data Pipeline & Partitioning
Saving raw high-resolution images to disk as PyTorch tensor files (`.pt`) is **not recommended** because it leads to memory exhaustion. Instead, save the partition indexes as CSV files containing image file paths and class labels.

```python
import pandas as pd
import json
import os
import numpy as np

def partition_highres_dataset(csv_path, output_dir, num_clients=5, alpha=0.3, seed=42):
    """
    Partitions dataset image paths using a Dirichlet distribution.
    Saves JSON files containing client image file lists.
    """
    np.random.seed(seed)
    df = pd.read_csv(csv_path)
    # Expected columns: 'image_id' (e.g. '000c14959856.png') and 'diagnosis' (0 to 4)
    
    labels = df['diagnosis'].values
    num_classes = len(np.unique(labels))
    client_files = [[] for _ in range(num_clients)]
    
    for class_id in range(num_classes):
        class_indices = df[df['diagnosis'] == class_id].index.values
        np.random.shuffle(class_indices)
        
        proportions = np.random.dirichlet([alpha] * num_clients)
        splits = (proportions * len(class_indices)).astype(int)
        splits[-1] = len(class_indices) - splits[:-1].sum()
        
        start = 0
        for client_id, split_size in enumerate(splits):
            client_files[client_id].extend(
                df.iloc[class_indices[start:start+split_size]].to_dict('records')
            )
            start += split_size
            
    os.makedirs(output_dir, exist_ok=True)
    for client_id in range(num_clients):
        out_path = os.path.join(output_dir, f"client_{client_id}_partition.json")
        with open(out_path, 'w') as f:
            json.dump(client_files[client_id], f, indent=4)
```

#### High-Resolution PyTorch Dataset
Implement a custom class that loads images dynamically from disk when queried:

```python
import torch
from torch.utils.data import Dataset
from PIL import Image

class FundusDataset(Dataset):
    def __init__(self, records, img_dir, transform=None):
        """
        Args:
            records (list): list of dicts with 'image_id' and 'diagnosis' keys
            img_dir (str): directory containing image files
            transform (callable, optional): transforms to apply
        """
        self.records = records
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        # Append extension if not present in the records
        img_name = record['image_id']
        if not img_name.endswith('.png'):
            img_name += '.png'
            
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        label = int(record['diagnosis'])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label
```

#### Fundus Image Transformations
Medical images require normalization and preprocessing. For fundus photographs, crop uninformative black borders, resize to $224\times224$ (or $512\times512$), and apply data augmentations to mitigate overfitting:

```python
from torchvision import transforms

def get_train_transforms(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        # Random rotation helps the model handle varying camera orientations
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        # Normalize using ImageNet statistics as a standard starting point
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

def get_eval_transforms(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
```

---

### 7.4 Model Backbone Migration (Deep Architectures)
Swap the custom `RetinaCNN` for an ImageNet pre-trained backbone. Pre-trained weights provide feature extractors that accelerate convergence and improve performance on limited clinical datasets.

Use the `timm` library to load architectures:
```bash
pip install timm
```

```python
import timm
import torch.nn as nn

def get_backbone(model_name='resnet50', num_classes=5, pretrained=True):
    """
    Loads a backbone and replaces the classification head.
    
    Recommended models:
      - 'resnet50' (industry standard baseline)
      - 'efficientnet_b0' (highly parameter-efficient, suitable for 12GB GPUs)
      - 'vit_base_patch16_224' (attention-based transformer model)
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model
```

#### Alignment of Trainable Parameters (BatchNorm Considerations)
Deep backbones contain many BatchNorm layers. When computing the proximal term, align the PyTorch `state_dict` parameters with trainable parameters. Setting `requires_grad=False` on frozen layers requires updating the proximal loop to regularize only active parameters:

```python
def train_fedprox_deep(model, dataloader, global_weights, mu, lr, epochs, device):
    global_state_dict = dict(zip(model.state_dict().keys(), global_weights))
    
    # Map only parameters that require gradients
    trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
    global_model_params = [
        torch.tensor(global_state_dict[name]).to(device)
        for name in trainable_names
    ]
    
    # Use AdamW optimizer for deep backbones or ViTs
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                 lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            batch_y = batch_y.flatten().long()
            
            optimizer.zero_grad()
            output = model(batch_x)
            ce_loss = criterion(output, batch_y)
            
            # Compute regularization only over active parameters
            prox_term = 0.0
            active_params = [p for p in model.parameters() if p.requires_grad]
            for local_param, global_param in zip(active_params, global_model_params):
                prox_term += torch.norm(local_param - global_param) ** 2
                
            loss = ce_loss + (mu / 2) * prox_term
            loss.backward()
            optimizer.step()
            
    return [p.cpu().numpy() for p in model.state_dict().values()], len(dataloader.dataset)
```

---

### 7.5 Memory Optimization & Performance Tuning on GPUs

When training deep networks (e.g., ResNet-50) on high-resolution images, memory consumption on a 12GB GPU increases. Use these memory management settings to prevent Out-Of-Memory (OOM) errors:

#### 1. Mixed Precision Training
Mixed precision (`torch.amp`) trains in 16-bit float (`fp16` or `bf16`), reducing memory usage and accelerating training on GPUs with Tensor Cores (such as the RTX A2000).

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler('cuda')

# In training step:
optimizer.zero_grad()
with autocast(device_type='cuda', dtype=torch.float16):
    output = model(batch_x)
    ce_loss = criterion(output, batch_y)
    
    prox_term = 0.0
    for local_param, global_param in zip(active_params, global_model_params):
        prox_term += torch.norm(local_param - global_param) ** 2
    loss = ce_loss + (mu / 2) * prox_term

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

#### 2. Gradient Accumulation
If memory constraints require a small batch size (e.g., 8 or 16), use gradient accumulation to simulate larger batch sizes (e.g., 64) before updating gradients:

```python
accumulation_steps = 4 # Simulates batch size = 16 * 4 = 64
optimizer.zero_grad()

for i, (batch_x, batch_y) in enumerate(dataloader):
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    
    with autocast(device_type='cuda', dtype=torch.float16):
        output = model(batch_x)
        ce_loss = criterion(output, batch_y)
        # Scale loss to average gradients across accumulation steps
        loss = (ce_loss + (mu/2) * prox_term) / accumulation_steps
        
    scaler.scale(loss).backward()
    
    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

#### 3. Efficient Memory Deallocation
Garbage collect models and clear the PyTorch CUDA cache between client simulations to free up VRAM:
```python
import gc

# Inside federated client loop
del local_model
gc.collect()
torch.cuda.empty_cache()
```

---

### 7.6 Ordinal Loss Formulations
Diabetic Retinopathy grading is an **ordinal classification task** because the target stages (0 to 4) represent progression. Standard Cross-Entropy loss treats classification errors uniformly (e.g., misclassifying a Grade 0 case as Grade 4 carries the same penalty as misclassifying it as Grade 1).

To incorporate ordinal relationships into the model, consider these loss formulations:
1.  **Regression with Mean Squared Error (MSE):**
    *   Set the classifier output to 1 node.
    *   Optimize using MSE loss.
    *   Convert output values back to integer classes during evaluation using rounding thresholds.
2.  **Ordinal Binary Classification (CORAL Loss):**
    *   Convert the 5-class task into 4 binary classification tasks (e.g., Is Grade > 0?, Is Grade > 1?, Is Grade > 2?, Is Grade > 3?).
    *   Use CORAL (Consistent Ordinal Regression for Neural Networks) to constrain predictions and ensure output consistency.

---

## Part 8: Phase 2 Research Expansion Plan

Motivated by our Phase 1 findings, the next research stage involves implementing an adaptive algorithm and comparing it against alternative baselines.

```
                              PHASE 2 WORKFLOW
                              
       ┌───────────────────────────────┴───────────────────────────────┐
       ▼                               ▼                               ▼
[Adaptive regularizer]       [Baseline: SCAFFOLD]            [Straggler Sweeps]
  - Calculate client drift     - Implement control variates    - Vary fraction: [0.0, 0.2, 0.4]
  - Scale local Mu dynamically - Dynamic variance reduction    - Test partial updates
```

### 8.1 The Proposed Adaptive Regularization Algorithm
Our Phase 1 results showed that a fixed $\mu$ value is suboptimal: a tight leash restricts learning under extreme heterogeneity, while a loose leash fails to prevent drift under moderate heterogeneity. 
We propose an adaptive regularizer that dynamically scales the proximal penalty $\mu_{i}^t$ for each client $i$ at round $t$ based on their gradient divergence:

$$\mu_i^t = \mu_{base} \cdot \left( \frac{\theta_i^t}{\bar{\theta}^t} \right)$$

Where:
*   $\theta_i^t = \|w_{local, i}^t - w_{global}^t\|_2$ is the parameter drift of client $i$.
*   $\bar{\theta}^t = \frac{1}{K} \sum_{k=1}^K \theta_k^t$ is the mean parameter drift across all clients at round $t$.
*   $\mu_{base}$ is the base regularization hyperparameter.

#### Algorithmic Rationale
*   Clients with above-average parameter drift are penalized with a tighter regularization constraint to restrict drift.
*   Clients with below-average drift are allowed more optimization freedom to adapt to local features.

```python
# Adaptive Mu server-side update calculation
def calculate_adaptive_mus(client_drifts, base_mu):
    drifts = np.array(client_drifts)
    mean_drift = drifts.mean()
    if mean_drift == 0:
        return [base_mu] * len(drifts)
    # Clamp scale factor to prevent division instabilities
    scale_factors = np.clip(drifts / mean_drift, 0.2, 5.0)
    return [float(base_mu * sf) for sf in scale_factors]
```

---

### 8.2 SCAFFOLD Baseline Implementation
SCAFFOLD (Karimireddy et al., 2020) utilizes state-dict-sized control variates to correct local client update directions:
*   **$c$:** Global control variate.
*   **$c_i$:** Local control variate for client $i$.

#### Local Update Rule
The local parameter updates are corrected using the control variates:
$$g_k(w) = \nabla F_k(w) + (c - c_k)$$

#### Control Variates Update Formulas
Upon completing local training, the client updates its local control variate:
$$c_i^{t+1} = c_i^t - c + \frac{1}{E \cdot \eta} (w^t - w_i^{t+1})$$
And the server updates the global control variate:
$$c^{t+1} = c^t + \frac{1}{K} \sum_{i=1}^K (c_i^{t+1} - c_i^t)$$

```python
# SCAFFOLD Local Training Step
def train_scaffold(model, dataloader, global_control, client_control, lr, epochs, device):
    """
    Local training step adjusted with SCAFFOLD control variate drift correction.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    
    # Map control variates to parameters
    g_control = [torch.tensor(gc).to(device) for gc in global_control]
    c_control = [torch.tensor(cc).to(device) for cc in client_control]
    
    model.train()
    for epoch in range(epochs):
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            batch_y = batch_y.flatten().long()
            
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            
            # Apply control variates correction to gradients
            for param, gc_val, cc_val in zip(model.parameters(), g_control, c_control):
                if param.grad is not None:
                    param.grad.data += (gc_val - cc_val)
                    
            optimizer.step()
            
    # Compute new local model parameters
    new_weights = [val.cpu().numpy() for val in model.state_dict().values()]
    return new_weights
```

---

### 8.3 Straggler Simulation Grid
To simulate heterogeneous communication latencies and resource constraints in real-world clinical deployments, vary the straggler fraction parameter:
*   **Straggler Fractions to Evaluate:** `[0.0, 0.2, 0.4]`
*   **Behavior:** Selected straggler clients perform only 1 local training epoch instead of the standard 3.
*   **Metric:** Evaluate convergence stability and final accuracy under varying straggler proportions.

---

## Part 9: Verification & Reproducibility Checklists

### 9.1 Phase 1 Re-run Validation
To verify the existing benchmark baseline:
1.  Run `01_setup_and_data.ipynb` to download the RetinaMNIST dataset and partition client data splits to disk.
2.  Execute `02_experiment_sweep.ipynb` to run the 60-configuration sweep. Verify execution logs update `experiment_summary.csv` and `round_metrics.csv`.
3.  Run `03_analysis_and_plots.ipynb` to verify that output statistics match the numbers in Part 5.

### 9.2 Migration Verification Steps
When adapting this codebase for high-resolution datasets:
- [ ] Confirm the custom dataloader uses paths to images on disk rather than serializing arrays, avoiding memory exhaustion.
- [ ] Verify image normalization values match the dataset statistics or backbone requirements (e.g., ImageNet statistics for standard models).
- [ ] Align the classification head in `timm` models to output 5 classes.
- [ ] Confirm the proximal regularization loop filters out non-trainable weights (e.g., BatchNorm buffers and frozen layers).
- [ ] Test the pipeline on a small subset (e.g., 2 clients, 2 rounds) on a GPU to verify VRAM limits and model convergence before running a full grid sweep.
