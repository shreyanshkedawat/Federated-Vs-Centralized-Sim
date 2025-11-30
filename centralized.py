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
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from model import generate_samples_from_dataset, plot_generated, get_num_classes
DATASET = 'femnist'  # choose from: cifar10, cifar5, mnist, femnist

np.random.seed(42)

# ---- Utilities ----

def generate_client_data(n_samples=50, train = True):
    """Generate client data from selected dataset."""
    return generate_samples_from_dataset(dataset=DATASET, n_samples=n_samples, train=train)


def softmax(logits):
    """Numerically stable softmax."""
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def predict_multiclass(params, X, num_classes=62):
    """Multi-class prediction using softmax."""
    n_features = X.shape[1]
    W = params[:n_features * num_classes].reshape(n_features, num_classes)
    b = params[n_features * num_classes:]
    logits = X.dot(W) + b
    return np.argmax(logits, axis=1)


def gd_step(params, X, y, lr=0.1, epochs=1, num_classes=62):
    """Gradient descent for multi-class softmax regression."""
    params = params.copy()
    n_features = X.shape[1]
    W = params[:n_features * num_classes].reshape(n_features, num_classes)
    b = params[n_features * num_classes:]
    
    for _ in range(epochs):
        # Forward pass
        logits = X.dot(W) + b
        probs = softmax(logits)
        
        # One-hot encode labels
        y_onehot = np.zeros((len(y), num_classes))
        y_onehot[np.arange(len(y)), y.astype(int)] = 1
        
        # Gradients
        grad_logits = (probs - y_onehot) / len(y)
        grad_W = X.T.dot(grad_logits)
        grad_b = np.sum(grad_logits, axis=0)
        
        # Update
        W -= lr * grad_W
        b -= lr * grad_b
    
    return np.concatenate([W.flatten(), b])


def bytes_to_gb(n_bytes: int) -> float:
    return n_bytes / (1024.0 ** 3)


# ---- Client ----
class Client:
    def __init__(self, cid):
        self.id = cid
        n_samples = np.random.randint(20, 120)
        self.X, self.y = generate_client_data(n_samples=n_samples)  # Now returns FEMNIST data
        self.deployed_model = None  # Will store model parameters after deployment
        # print(self.id, end= " ")
    
    def receive_model(self, model_params):
        """Step 3: Client receives trained model from server"""
        self.deployed_model = model_params.copy()

# ---- Central Server ----
class CentralServer:
    def __init__(self, num_classes=None):
        # Multi-class softmax parameters sized by selected dataset
        self.num_classes = num_classes or get_num_classes(DATASET)
        n_features = 3072
        self.params = np.random.randn(n_features * self.num_classes + self.num_classes) * 0.01
        self.total_upload_gb = 0.0
        self.total_download_gb = 0.0  # Track model deployment cost
        # Data splits
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None

    def _accumulate_upload_cost(self, X_batch, y_batch):
        # Estimate size as transmitted payload (use array nbytes; cast labels to uint8 for realistic size)
        bytes_size = X_batch.nbytes + y_batch.astype(np.uint8).nbytes
        self.total_upload_gb += bytes_to_gb(bytes_size)
        return bytes_to_gb(bytes_size)

    def collect_all_data_from_clients(self, clients, test_size=0.2, val_size=0.1):
        # Step 1: ONE-TIME DATA UPLOAD from all clients to server
        # Creates train/val/test splits. test_size and val_size are proportions of full data.
        X_all = []
        y_all = []
        upload_gb = 0.0
        for c in clients:
            X_all.append(c.X)
            y_all.append(c.y)
            upload_gb += self._accumulate_upload_cost(c.X, c.y)
        X_all = np.vstack(X_all)
        y_all = np.concatenate(y_all)
        # First split off test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=42, stratify=y_all
        )
        # Now split train_val into train and val; compute relative val fraction
        relative_val = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=relative_val, random_state=43, stratify=y_train_val
        )
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test
        print(f"Step 1 (Data Collection): Uploaded {upload_gb:.4f} GB from {len(clients)} clients")
        print(f"  Train samples: {len(self.y_train)}, Val samples: {len(self.y_val)}, Test samples: {len(self.y_test)}")
        return upload_gb

    def train_one_epoch(self, lr=0.1):
        # Step 2: LOCAL SERVER TRAINING (no client communication)
        self.params = gd_step(self.params, self.X_train, self.y_train, lr=lr, epochs=1, num_classes=self.num_classes)

    def evaluate_train_val(self):
        if self.X_train is None or self.X_val is None:
            return None, None
        train_acc = accuracy_score(self.y_train, predict_multiclass(self.params, self.X_train, num_classes=self.num_classes))
        val_acc = accuracy_score(self.y_val, predict_multiclass(self.params, self.X_val, num_classes=self.num_classes))
        return train_acc, val_acc

    def evaluate_test(self):
        if self.X_test is None:
            return None
        return accuracy_score(self.y_test, predict_multiclass(self.params, self.X_test, num_classes=self.num_classes))
    
    def deploy_model_to_clients(self, clients):
        """Step 3: Deploy trained model to all clients (download cost)"""
        # model_size_bytes = self.params.nbytes
        model_size_mb = 20
        download_gb = 0.0
        
        for c in clients:
            c.receive_model(self.params)
            download_gb += model_size_mb/1024
        
        self.total_download_gb = download_gb
        print(f"Step 3 (Deployment): Deployed model to {len(clients)} clients")
        print(f"  Model size: {model_size_mb} MB")
        print(f"  Total download cost: {download_gb:.6f} GB")
        return download_gb


# ---- Simulation Driver ----
def run_centralized_simulation(num_clients=1000, num_epochs=50, lr=0.1, test_size=0.2, val_size=0.1, desired_acc=None, patience=10):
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
    # Save a sample visualization of initial client data
    os.makedirs('results', exist_ok=True)
    sample_X, sample_y = generate_client_data(n_samples=40, train=True)
    plot_generated(sample_X, sample_y)
    plt.savefig(f"results/centralized_initial_samples_{DATASET}.png", dpi=120)
    total_comm_gb = server.collect_all_data_from_clients(clients, test_size=test_size, val_size=val_size)

    # STEP 2: LOCAL SERVER TRAINING (no network communication)
    print(f"\nStep 2 (Training): Running {num_epochs} epochs on server (no client communication)...")
    epoch_stats = []
    
    best_val_acc = -np.inf
    epochs_no_improve = 0
    for epoch in range(1, num_epochs + 1):
        server.train_one_epoch(lr=lr)
        train_acc, val_acc = server.evaluate_train_val()
        epoch_stats.append({
            "epoch": epoch,
            "total_comm_gb": total_comm_gb,  # Constant - no new communication
            "train_acc": train_acc,
            "val_acc": val_acc,
        })
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

        # Early stopping for desired accuracy
        if desired_acc is not None and val_acc is not None and val_acc >= desired_acc:
            print(f"\nDesired validation accuracy {desired_acc:.4f} reached at epoch {epoch}. Stopping early.")
            break

        # # Early stopping for overfitting (no improvement in val_acc for 'patience' epochs)
        # if val_acc is not None:
        #     abs_tol = 1e-4
        #     if (val_acc - best_val_acc) > abs_tol:
        #         best_val_acc = val_acc
        #         epochs_no_improve = 0
        #     else:
        #         epochs_no_improve += 1
        #     if epochs_no_improve >= patience:
        #         print(f"\nEarly stopping: Validation accuracy did not improve for {patience} consecutive epochs (possible overfitting). Stopping at epoch {epoch}.")
        #         break

    stats_df = pd.DataFrame(epoch_stats)
    final_test_acc = server.evaluate_test()
    
    # STEP 3: MODEL DEPLOYMENT (optional - download communication)
    print()
    download_gb = server.deploy_model_to_clients(clients)
    total_comm_gb_with_deployment = total_comm_gb + download_gb
    
    return server, clients, stats_df, final_test_acc, total_comm_gb, download_gb, total_comm_gb_with_deployment


# ---- Run + Plots ----
if __name__ == "__main__":
    server, clients, stats_df, final_test_acc, upload_gb, download_gb, total_comm_gb = run_centralized_simulation(
        num_clients=1000, num_epochs=3000, lr=0.1, test_size=0.2, val_size=0.1, desired_acc = 0.70
    )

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
    plt.figure(figsize=(12, 8))

    # (2) Accuracy vs epochs (Train & Validation)
    plt.subplot(2, 2, 1)
    plt.plot(stats_df["epoch"], stats_df["val_acc"], marker="o", color="orange", label="Validation", markersize=3)
    plt.plot(stats_df["epoch"], stats_df["train_acc"], marker="s", color="blue", alpha=0.7, label="Train", markersize=3)
    plt.xlabel("Training Epoch (no communication)")
    plt.ylabel("Accuracy")
    plt.title("Train & Validation Accuracy vs Epochs")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # (3) Communication cost vs epochs (flat line - one-time upload)
    plt.subplot(2, 2, 2)
    plt.axhline(y=total_comm_gb, color="purple", linewidth=2, label=f"One-time upload: {total_comm_gb:.4f} GB")
    plt.scatter([1], [total_comm_gb], color="red", s=100, zorder=5, label="Initial data collection")
    plt.xlabel("Training Epoch")
    plt.ylabel("Total Communication (GB)")
    plt.title("Communication Cost (Constant After Initial Upload)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, len(stats_df) + 1)

    # (4) Validation Accuracy vs communication (constant comm) + final test point
    plt.subplot(2, 2, 3)
    plt.plot(stats_df["total_comm_gb"], stats_df["val_acc"], marker="o", color="orange", markersize=3, label="Validation")
    # final test accuracy point
    plt.scatter([total_comm_gb], [final_test_acc], color="green", marker="*", s=120, label=f"Final Test: {final_test_acc:.3f}")
    plt.xlabel("Total Communication (GB)")
    plt.ylabel("Accuracy")
    plt.title("Validation/Test Accuracy vs Communication")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # (5) Summary panel: total communication + final test accuracy
    plt.subplot(2, 2, 4)
    plt.axis('off')
    summary_lines = [
        f"Model: Softmax Regression (linear)",
        f"Dataset: {DATASET}",
        f"Clients: {len(clients)} | Epochs: {len(stats_df)}",
        f"Total Upload (GB): {upload_gb:.4f}",
        f"Total Download (GB): {download_gb:.6f}",
        f"Total Communication (GB): {total_comm_gb:.4f}",
        f"Final Train Accuracy: {stats_df['train_acc'].iloc[-1]:.4f}",
        f"Final Val Accuracy: {stats_df['val_acc'].iloc[-1]:.4f}",
        f"Final Test Accuracy: {final_test_acc:.4f}",
    ]
    text = "\n".join(summary_lines)
    plt.text(0.02, 0.98, text, va='top', ha='left', fontsize=12, family='monospace')

    plt.tight_layout()
    
    # Save plots and statistics
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/centralized_learning_plots.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved plots to: results/centralized_learning_plots.png")
    
    stats_df.to_csv('results/centralized_stats.csv', index=False)
    print(f"Saved statistics to: results/centralized_stats.csv")
    
    plt.show()
    
    print("\nFinal Results:")
    print(f"  Final Test Accuracy:        {final_test_acc:.4f}")
    print(f"  Final Validation Accuracy:  {stats_df['val_acc'].iloc[-1]:.4f}")
    print(f"  Final Train Accuracy:       {stats_df['train_acc'].iloc[-1]:.4f}")
    print(f"  Total Epochs:               {len(stats_df)}")
    print(f"  Upload Communication:       {upload_gb:.4f} GB")
    print(f"  Download Communication:     {download_gb:.6f} GB")
    print(f"  Total Communication:        {total_comm_gb:.4f} GB\n")
