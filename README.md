# Federated Learning vs Centralized Learning Simulation

A comprehensive simulation comparing **Federated Learning** and **Centralized Learning** approaches for distributed machine learning, implemented with multi-class softmax regression on vision datasets.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Datasets](#datasets)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Key Concepts](#key-concepts)

---

## 🔍 Overview

This project simulates and compares two fundamental approaches to distributed machine learning:

### **Centralized Learning**
- **Step 1**: All clients upload their raw data to a central server (one-time communication)
- **Step 2**: Server trains a global model on aggregated data (no client communication during training)
- **Step 3**: Deploy trained model back to clients (optional)

### **Federated Learning**
- Clients keep data locally and only share model updates
- Semi-synchronous FL@Scale protocol: client selection, local training, asynchronous aggregation
- Simulates realistic conditions: device heterogeneity, battery constraints, network failures, dropout

---

## ✨ Features

### Centralized Learning
- ✅ One-time data upload simulation
- ✅ Full-batch gradient descent training
- ✅ Early stopping (desired accuracy & overfitting detection)
- ✅ Train/validation/test split management
- ✅ Communication cost tracking (upload + deployment)

### Federated Learning
- ✅ 1000+ heterogeneous clients (battery, bandwidth, compute, memory)
- ✅ Realistic device profiles (low/mid/high-end devices)
- ✅ Client selection based on eligibility scores
- ✅ Local training with variable epochs (device-dependent)
- ✅ Dropout and failure simulation (network + battery)
- ✅ FedAvg aggregation with asynchronous arrivals
- ✅ Separate evaluation pool (no data leakage)
- ✅ Early stopping with patience mechanism

### Common Features
- 📊 Multi-class softmax regression (up to 62 classes)
- 📈 Comprehensive visualization (accuracy, communication cost, convergence)
- 💾 Statistics export to CSV
- 🎨 Sample data visualization

---

## 📊 Datasets

Supports multiple vision datasets through a unified interface:

| Dataset | Classes | Resolution | Type | Samples |
|---------|---------|------------|------|---------|
| **FEMNIST** | 62 | 28×28 (padded to 32×32) | Grayscale | ~800K |
| **MNIST** | 10 | 28×28 (padded to 32×32) | Grayscale | 70K |
| **CIFAR-10** | 10 | 32×32 | RGB | 60K |
| **CIFAR-5** | 5 | 32×32 | RGB (subset) | 30K |

**Current default**: FEMNIST (Extended MNIST with digits + letters)

### Sample Data Visualization

![FEMNIST Sample Data](results/federated_initial_samples_femnist.png)

*Sample client data showing heterogeneous character distribution across 62 classes*

---

## 🏗️ Architecture

### Model
- **Type**: Multi-class Softmax Regression (linear classifier)
- **Input**: Flattened 32×32×3 images → 3072 features
- **Output**: 62 classes (FEMNIST) / adjustable per dataset
- **Parameters**: ~190K (3072 × 62 weights + 62 biases)
- **Optimizer**: Full-batch gradient descent (centralized) / local GD (federated)

### Client Heterogeneity Model

```python
Device Profiles:
├── Low-end (50%): speed=0.2-0.8x, memory=50-150MB, high dropout
├── Mid-range (42%): speed=1-3x, memory=200-400MB, moderate dropout  
└── High-end (8%): speed=5-12x, memory=450-850MB, low dropout

Connection Types:
├── Free (70%): 0.5-6 Mbps, 60-300ms latency, 12-45% dropout
└── Paid (30%): 10-100 Mbps, 10-120ms latency, 1-8% dropout

Battery: Beta(1.3, 2.2) × 100, drains during training
Online Probability: Beta(2, 3) per client
```

---

## 🚀 Installation

### Prerequisites
- **Python**: 3.13.1 (tested) or 3.8+
- **pip**: Package installer for Python

### Required Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| numpy | 1.26.4 | Numerical computing & array operations |
| pandas | 2.2.3 | Data manipulation & CSV export |
| scikit-learn | 1.6.1 | Train/test split, metrics |
| torch | 2.6.0 | PyTorch (dataset loading) |
| torchvision | 0.21.0 | Vision datasets (CIFAR, MNIST, EMNIST) |
| matplotlib | 3.10.1 | Visualization & plotting |

### Setup
```bash
# Clone/download the project
cd federated/

# Install dependencies
pip install -r requirements.txt

# Data will auto-download to ./data/ on first run
```

**Alternative (manual installation)**:
```bash
pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.6.1 \
            torch==2.6.0 torchvision==0.21.0 matplotlib==3.10.1
```

---

## 💻 Usage

### Run Centralized Learning
```bash
python centralized.py
```

**Configuration** (edit in `centralized.py`):
```python
run_centralized_simulation(
    num_clients=1000,       # Number of data sources
    num_epochs=3000,        # Max training epochs
    lr=0.05,                # Learning rate
    test_size=0.2,          # Test split ratio
    val_size=0.1,           # Validation split ratio
    desired_acc=0.70,       # Target accuracy (early stop)
    patience=10             # Overfitting patience
)
```

### Run Federated Learning
```bash
python federated.py
```

**Configuration** (edit in `federated.py`):
```python
run_simulation(
    num_clients=1000,              # Total client population
    clients_per_round=120,         # Selected per round
    max_rounds=3000,               # Max FL rounds
    desired_acc=0.90,              # Target accuracy
    reporting_window=20.0,         # Deadline (seconds)
    eval_clients_per_round=100,    # Evaluation sample
    eval_interval=10,              # Eval every N rounds
    patience=5                     # Early stop patience
)
```

### Generate Plots Only
```bash
python federated_plots.py  # Uses results/federated_stats.csv
```

### Switch Dataset
Edit the `DATASET` variable in `centralized.py` or `federated.py`:
```python
DATASET = 'femnist'  # Options: 'femnist', 'mnist', 'cifar10', 'cifar5'
```

---

## 📈 Results

### Centralized Learning Performance

![Centralized Learning Results](results/centralized_learning_plots.png)

**Key Metrics**:
- **Final Test Accuracy**: ~70% (FEMNIST, 62 classes)
- **Total Communication**: ~0.79 GB (one-time upload)
- **Training**: 0 GB (local computation)
- **Deployment**: ~20 MB (model distribution)
- **Convergence**: ~100-200 epochs typical

**Advantages**:
- ✅ Fast convergence (direct access to all data)
- ✅ Minimal communication rounds
- ✅ Simple to implement and debug

**Disadvantages**:
- ❌ Privacy: raw data must leave devices
- ❌ Large initial upload cost
- ❌ Single point of failure

---

### Federated Learning Performance

![Federated Learning Results](results/federated_learning_plots.png)

**Key Metrics** (typical run):
- **Final Evaluation Accuracy**: ~85-90% (with patience=5)
- **Total Communication**: ~150-300 GB (cumulative over rounds)
- **Download %**: ~70% (server → clients: model distribution)
- **Upload %**: ~30% (clients → server: parameter updates)
- **Rounds to Convergence**: 200-500 rounds typical
- **Success Rate**: ~40-50% clients per round (dropout/failures)

**Communication Breakdown**:
```
Per Round Communication:
├── Download: ~2.4 GB (120 clients × 20 MB model)
└── Upload: ~1.0 GB (50-60 arrivals × 20 MB updates)
Total: ~3.4 GB per round
```

**Advantages**:
- ✅ Privacy: data never leaves devices
- ✅ Scalable to millions of devices
- ✅ Robust to individual failures

**Disadvantages**:
- ❌ Higher total communication cost
- ❌ Slower convergence (non-IID data, partial participation)
- ❌ Complex orchestration

---

### Comparison Table

| Metric | Centralized | Federated |
|--------|-------------|-----------|
| **Privacy** | ❌ Data uploaded | ✅ Data stays local |
| **Communication** | 0.79 GB (one-time) | 150-300 GB (cumulative) |
| **Convergence Speed** | Fast (~100 epochs) | Slow (~300 rounds) |
| **Scalability** | Limited (server storage) | High (1000s of clients) |
| **Fault Tolerance** | Low (SPOF) | High (failures tolerated) |
| **Final Accuracy** | ~70% | ~85-90% |
| **Deployment Complexity** | Simple | Complex |

---

## 📁 Project Structure

```
federated/
├── centralized.py              # Centralized learning simulation
├── federated.py                # Federated learning simulation
├── federated_plots.py          # Standalone plotting script
├── model.py                    # Unified dataset loader & utilities
├── README.md                   # This file
├── data/                       # Auto-downloaded datasets
│   ├── cifar-10-batches-py/
│   ├── MNIST/
│   └── EMNIST/
└── results/                    # Generated outputs
    ├── centralized_stats.csv           # Epoch-level metrics
    ├── federated_stats.csv             # Round-level metrics
    ├── centralized_learning_plots.png  # Centralized visualization
    ├── federated_learning_plots.png    # Federated visualization
    ├── centralized_initial_samples_femnist.png
    └── federated_initial_samples_femnist.png
```

---

## 🧠 Key Concepts

### Early Stopping

**Desired Accuracy Stopping**:
```python
if val_acc >= desired_acc:
    print(f"Desired accuracy {desired_acc} reached. Stopping.")
    break
```

**Overfitting Detection** (Patience-based):
```python
if no improvement for `patience` consecutive evaluations:
    print(f"Early stopping: no improvement for {patience} rounds.")
    break
```

### FedAvg Aggregation

```python
# Weighted average by sample count
global_params = Σ(n_i / N) × local_params_i
where n_i = samples on client i, N = total samples
```

### Client Selection Eligibility Score

```python
score = (battery/100) × 0.40 +      # Battery level
        (bandwidth/100) × 0.25 +     # Network speed
        (compute/12) × 0.20 +        # Training speed
        (memory/850) × 0.15          # Memory capacity

selection_prob = score / Σ(scores)   # Softmax-like selection
```

### Training Time Simulation

```python
train_time = base_epoch_time × effective_epochs / training_speed
upload_time = model_size_mb / bandwidth_mbps
total_time = train_time + latency/1000 + upload_time
```

---

## 📊 CSV Output Format

### Centralized Stats (`centralized_stats.csv`)
```csv
epoch,total_comm_gb,train_acc,val_acc
1,0.7890,0.2145,0.2137
2,0.7890,0.3126,0.3111
...
```

### Federated Stats (`federated_stats.csv`)
```csv
round,accepted,rejected,arrivals,client_eval_acc,total_comm_gb,download_pct,upload_pct
1,120,244,50,,3.32,70.59,29.41
10,120,265,56,0.6234,33.34,70.28,29.72
20,120,220,61,0.7456,66.70,69.97,30.03
...
```

---

## 🔬 Experimental Notes

### Hyperparameter Tuning

**Centralized**:
- Learning rate: 0.01-0.1 (0.05 default)
- Batch size: Full-batch works well for softmax
- Patience: 10-20 epochs

**Federated**:
- Clients per round: 10-20% of population (100-200)
- Local epochs: 1-5 (3 default, device-dependent)
- Learning rate: 0.05-0.1
- Reporting window: 15-30 seconds
- Patience: 3-10 evaluation rounds

### Known Limitations

1. **Simplistic Model**: Linear classifier limits accuracy ceiling
2. **Simulated Time**: Not real wall-clock, proportional estimates
3. **IID Assumption**: Clients sample uniformly from dataset (not truly non-IID)
4. **No Compression**: Full parameter transmission (no quantization/sparsification)
5. **No Differential Privacy**: Raw gradients/parameters shared

### Future Enhancements

- [ ] Neural network models (CNN for vision tasks)
- [ ] True non-IID data splits (Dirichlet distribution, label skew)
- [ ] Gradient compression & quantization
- [ ] Differential privacy mechanisms
- [ ] Byzantine-robust aggregation
- [ ] Personalized federated learning
- [ ] Cross-device and cross-silo scenarios

---

## 📖 References

- **FedAvg**: [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629) (McMahan et al., 2017)
- **FL@Scale**: [Towards Federated Learning at Scale: System Design](https://arxiv.org/abs/1902.01046) (Bonawitz et al., 2019)
- **FEMNIST**: [LEAF: A Benchmark for Federated Settings](https://arxiv.org/abs/1812.01097) (Caldas et al., 2018)

---

## 🎯 Conclusions

### Experimental Findings

Our controlled comparison (same model, optimizer, learning rate, dataset, target accuracy) reveals:

**Communication Cost Trade-off**:
- Federated Learning requires **~190-380× higher communication** to reach the same accuracy as Centralized Learning
- CL: 0.79 GB one-time upload
- FL: 150-300 GB cumulative over hundreds of rounds
- FL's iterative model exchange and partial participation necessitate more rounds

**Training Efficiency**:
- CL converges faster (~100-200 epochs) with direct data access
- FL requires more rounds (~200-500) due to non-IID data and asynchronous aggregation

### When to Use Each Approach

#### ✅ Federated Learning Wins

**1. Large-Scale Data (Petabytes+)**
- *Example*: Autonomous vehicles, city-wide camera networks
- *Math*: 1M cars × 50 GB video/day = 50 Exabytes/day
- *Why*: Uploading this data is physically/financially impossible; FL keeps data local, sends only 100 MB models
- *Savings*: Billions in bandwidth costs

**2. Large-Scale Clients (Billions of Devices)**
- *Example*: Android Gboard, smart IoT devices
- *Math*: 1 Billion active devices
- *Why*: CL server bottleneck—managing 1B simultaneous connections is prohibitively expensive; FL talks to small subsets (e.g., 10K at a time)
- *Benefit*: Distributed compute—offload processing to user devices

#### ✅ Centralized Learning Wins

**3. Large-Scale Models (LLMs, Foundation Models)**
- *Example*: GPT-4, Gemini (175B parameters, 350-700 GB)
- *Why*: FL fails—cannot fit massive models on edge devices (6 GB phone RAM vs 700 GB model)
- *Requirement*: Supercomputer clusters with thousands of GPUs and high-speed interconnects

### Summary

**Privacy & Scale** → Use Federated Learning  
**Speed & Simplicity** → Use Centralized Learning  
**Massive Models** → Use Centralized Learning (FL infeasible)

---

## 🤝 Contributing

This is an educational/research simulation. Feel free to:
- Add new datasets via `DATASET_REGISTRY` in `model.py`
- Implement advanced optimizers (SGD, Adam)
- Add compression or privacy mechanisms
- Experiment with different aggregation strategies

---

## 📄 License

MIT License - feel free to use for educational and research purposes.

---

## 🙏 Acknowledgments

Built for ML course project at BITS Pilani, demonstrating practical trade-offs between centralized and federated learning paradigms.

**Author**: Shreyansh Kedawat  
**Course**: Machine Learning (Semester 3.2)  
**Institution**: BITS Pilani

---

*Last Updated: November 30, 2025*
