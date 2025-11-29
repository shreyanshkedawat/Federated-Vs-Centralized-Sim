# Centralized Learning Simulation: Standard One-Time Upload Model
# - Simulates N clients with heterogeneous local datasets
# - Step 1 (Data Collection): Clients upload ALL raw data to server ONCE at the beginning
# - Step 2 (Training): Server trains locally on aggregated data for multiple epochs (no client communication)
# - Step 3 (Deployment): Model could be sent back to clients (optional)
# - Communication cost = one-time upload in GB (no rounds during training)
# - Tracks accuracy progression over training epochs (internal server iterations, not network events)
# - Produces plots: data visualization, accuracy vs epochs, comm cost (constant), accuracy vs communication

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

np.random.seed(42)

# ---- Utilities ----

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def predict_proba(params, X):
    w, b = params[:-1], params[-1]
    return sigmoid(X.dot(w) + b)


def predict(params, X):
    return (predict_proba(params, X) >= 0.5).astype(int)


def gd_step(params, X, y, lr=0.05, epochs=1):
    params = params.copy()
    w, b = params[:-1], params[-1]
    for _ in range(epochs):
        probs = sigmoid(X.dot(w) + b)
        grad_w = X.T.dot(probs - y) / max(1, len(y))
        grad_b = np.mean(probs - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return np.concatenate([w, np.array([b])])


def generate_client_data(n_samples=50, balanced=True, center_shift=1.0):
    if balanced:
        n0 = n_samples // 2
        n1 = n_samples - n0
    else:
        p = np.random.beta(2, 5)
        n1 = int(n_samples * p)
        n0 = n_samples - n1
    X0 = np.random.normal(loc=[-center_shift, -center_shift], scale=1.0, size=(n0, 2))
    X1 = np.random.normal(loc=[center_shift, center_shift], scale=1.0, size=(n1, 2))
    X = np.vstack([X0, X1]) if len(X0) and len(X1) else np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = np.random.permutation(len(y))
    return X[perm], y[perm]


def bytes_to_gb(n_bytes: int) -> float:
    return n_bytes / (1024.0 ** 3)


# ---- Client ----
class Client:
    def __init__(self, cid):
        self.id = cid
        n_samples = np.random.randint(20, 120)
        self.X, self.y = generate_client_data(n_samples=n_samples)
        self.deployed_model = None  # Will store model parameters after deployment
    
    def receive_model(self, model_params):
        """Step 3: Client receives trained model from server"""
        self.deployed_model = model_params.copy()
    
    def evaluate_local(self):
        """Evaluate deployed model on local data"""
        if self.deployed_model is None:
            return None
        predictions = predict(self.deployed_model, self.X)
        return accuracy_score(self.y, predictions)




# ---- Central Server ----
class CentralServer:
    def __init__(self):
        self.params = np.zeros(3)  # 2 weights + 1 bias
        self.total_upload_gb = 0.0
        self.total_download_gb = 0.0  # Track model deployment cost
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

    def _accumulate_upload_cost(self, X_batch, y_batch):
        # Estimate size as transmitted payload (use array nbytes; cast labels to uint8 for realistic size)
        bytes_size = X_batch.nbytes + y_batch.astype(np.uint8).nbytes
        self.total_upload_gb += bytes_to_gb(bytes_size)
        return bytes_to_gb(bytes_size)

    def collect_all_data_from_clients(self, clients, test_size=0.2):
        # Step 1: ONE-TIME DATA UPLOAD from all clients to server
        # This is the ONLY communication event in standard centralized learning
        X_all = []
        y_all = []
        upload_gb = 0.0
        for c in clients:
            X_all.append(c.X)
            y_all.append(c.y)
            upload_gb += self._accumulate_upload_cost(c.X, c.y)
        X_all = np.vstack(X_all)
        y_all = np.concatenate(y_all)
        # Split once; test set remains fixed
        X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=test_size, random_state=42, stratify=y_all)
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        print(f"Step 1 (Data Collection): Uploaded {upload_gb:.4f} GB from {len(clients)} clients")
        print(f"  Training samples: {len(self.y_train)}, Test samples: {len(self.y_test)}")
        return upload_gb



    def train_one_epoch(self, lr=0.05):
        # Step 2: LOCAL SERVER TRAINING (no client communication)
        self.params = gd_step(self.params, self.X_train, self.y_train, lr=lr, epochs=1)

    def evaluate(self):
        if self.X_train is None:
            return None, None
        train_acc = accuracy_score(self.y_train, predict(self.params, self.X_train))
        test_acc = accuracy_score(self.y_test, predict(self.params, self.X_test)) if self.X_test is not None else None
        return train_acc, test_acc
    
    def deploy_model_to_clients(self, clients):
        """Step 3: Deploy trained model to all clients (download cost)"""
        # model_size_bytes = self.params.nbytes
        model_size_bytes = 3e7
        download_gb = 0.0
        
        for c in clients:
            c.receive_model(self.params)
            download_gb += bytes_to_gb(model_size_bytes)
        
        self.total_download_gb = download_gb
        print(f"Step 3 (Deployment): Deployed model to {len(clients)} clients")
        print(f"  Model size: {model_size_bytes} bytes")
        print(f"  Total download cost: {download_gb:.6f} GB")
        return download_gb


# ---- Simulation Driver ----
def run_centralized_simulation(num_clients=1000, num_epochs=50, lr=0.05, test_size=0.2):
    """
    Standard Centralized Learning:
    - Step 1: ONE-TIME data upload from all clients (communication event)
    - Step 2: Server trains locally for num_epochs (NO client communication)
    - Step 3: (Optional) Deploy model back to clients
    """
    clients = [Client(i) for i in range(num_clients)]
    server = CentralServer()

    # STEP 1: ONE-TIME DATA COLLECTION (the only communication in centralized learning)
    print("\n" + "="*60)
    print("CENTRALIZED LEARNING SIMULATION")
    print("="*60)
    total_comm_gb = server.collect_all_data_from_clients(clients, test_size=test_size)
    
    # Sample data for visualization
    sample_idx = np.random.choice(len(server.y_train), size=min(2000, len(server.y_train)), replace=False)
    X_vis = server.X_train[sample_idx]
    y_vis = server.y_train[sample_idx]

    # STEP 2: LOCAL SERVER TRAINING (no network communication)
    print(f"\nStep 2 (Training): Running {num_epochs} epochs on server (no client communication)...")
    epoch_stats = []
    
    for epoch in range(1, num_epochs + 1):
        server.train_one_epoch(lr=lr)
        train_acc, test_acc = server.evaluate()

        epoch_stats.append({
            "epoch": epoch,
            "total_comm_gb": total_comm_gb,  # Constant - no new communication
            "train_acc": train_acc,
            "test_acc": test_acc,
        })
        
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}: Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}")

    stats_df = pd.DataFrame(epoch_stats)
    
    # STEP 3: MODEL DEPLOYMENT (optional - download communication)
    print()
    download_gb = server.deploy_model_to_clients(clients)
    total_comm_gb_with_deployment = total_comm_gb + download_gb
    
    return server, clients, stats_df, (X_vis, y_vis), total_comm_gb, download_gb, total_comm_gb_with_deployment


# ---- Run + Plots ----
if __name__ == "__main__":
    server, clients, stats_df, (X_vis, y_vis), upload_gb, download_gb, total_comm_gb = run_centralized_simulation(
        num_clients=1000, num_epochs=50, lr=0.05, test_size=0.2
    )

    # Evaluate model on a sample of clients
    sample_clients = np.random.choice(clients, size=min(100, len(clients)), replace=False)
    client_accuracies = [c.evaluate_local() for c in sample_clients]
    avg_client_acc = np.mean([acc for acc in client_accuracies if acc is not None])

    # Communication summary
    print(f"\n{'='*60}")
    print("Communication Cost Summary (Centralized Learning)")
    print(f"{'='*60}")
    print(f"Upload (Clients→Server, Step 1):      {upload_gb:.4f} GB")
    print(f"Training (Step 2):                     0.00 GB (local computation only)")
    print(f"Download (Server→Clients, Step 3):     {download_gb:.6f} GB")
    print(f"Total Communication:                   {total_comm_gb:.4f} GB")
    print(f"{'='*60}\n")

    # Plots
    plt.figure(figsize=(12, 7))

    # (1) Data visualization
    plt.subplot(2, 2, 1)
    plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, s=12, cmap="coolwarm", alpha=0.7)
    plt.title("Centralized Training Data (sampled)")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True, alpha=0.3)

    # (2) Accuracy vs epochs
    plt.subplot(2, 2, 2)
    plt.plot(stats_df["epoch"], stats_df["test_acc"], marker="o", color="blue", label="Test", markersize=4)
    plt.plot(stats_df["epoch"], stats_df["train_acc"], marker="s", color="orange", alpha=0.7, label="Train", markersize=3)
    plt.xlabel("Training Epoch (no communication)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Epochs (Centralized)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # (3) Communication cost vs epochs (flat line - one-time upload)
    plt.subplot(2, 2, 3)
    plt.axhline(y=total_comm_gb, color="purple", linewidth=2, label=f"One-time upload: {total_comm_gb:.4f} GB")
    plt.scatter([1], [total_comm_gb], color="red", s=100, zorder=5, label="Initial data collection")
    plt.xlabel("Training Epoch")
    plt.ylabel("Total Communication (GB)")
    plt.title("Communication Cost (Constant After Initial Upload)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, len(stats_df) + 1)

    # (4) Accuracy vs communication (vertical line since comm is constant)
    plt.subplot(2, 2, 4)
    plt.plot(stats_df["total_comm_gb"], stats_df["test_acc"], marker="o", color="green", markersize=4)
    plt.xlabel("Total Communication (GB)")
    plt.ylabel("Test Accuracy")
    plt.title("Accuracy vs Communication (Centralized)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    
    print("\nFinal Results:")
    print(f"  Final Test Accuracy:        {stats_df['test_acc'].iloc[-1]:.4f}")
    print(f"  Final Train Accuracy:       {stats_df['train_acc'].iloc[-1]:.4f}")
    print(f"  Avg Client Accuracy (deployed): {avg_client_acc:.4f}")
    print(f"  Total Epochs:               {len(stats_df)}")
    print(f"  Upload Communication:       {upload_gb:.4f} GB")
    print(f"  Download Communication:     {download_gb:.6f} GB")
    print(f"  Total Communication:        {total_comm_gb:.4f} GB\n")
