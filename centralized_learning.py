# Centralized Learning Simulation for comparison with Federated Learning
#
# - Server collects data from all 1000 clients directly
# - Training is done centrally on the server with all client data
# - Uses same model (logistic regression), same hyperparameters, same data generation
# - No model/config sent to clients - only data is transferred to server
# - Client characteristics (battery, connection, compute) affect data transfer success/failure
#
# NOTE: This is for educational comparison with federated.py to show the difference
# between centralized and federated learning approaches.

import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pandas as pd
np.random.seed(42)

# ---------- Utility functions & simple logistic model (same as federated.py) ----------
def sigmoid(x): 
    return 1 / (1 + np.exp(-x))

def predict_proba(params, X):
    w, b = params[:-1], params[-1]
    return sigmoid(X.dot(w) + b)

def predict(params, X):
    return (predict_proba(params, X) >= 0.5).astype(int)

def centralized_sgd(params, X, y, lr=0.3, epochs=3):
    """Central training with batch gradient descent"""
    params = params.copy()
    w, b = params[:-1], params[-1]
    for _ in range(epochs):
        probs = sigmoid(X.dot(w) + b)
        grad_w = X.T.dot(probs - y) / max(1, len(y))
        grad_b = np.mean(probs - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return np.concatenate([w, np.array([b])])

# ---------- Data generation (same as federated.py) ----------
def generate_client_data(n_samples=50, balanced=True, center_shift=0.5):
    if balanced:
        n0 = n_samples // 2
        n1 = n_samples - n0
    else:
        p = np.random.beta(2,5)
        n1 = int(n_samples * p)
        n0 = n_samples - n1
    X0 = np.random.normal(loc=[-center_shift,-center_shift], scale=1.0, size=(n0,2))
    X1 = np.random.normal(loc=[center_shift,center_shift], scale=1.0, size=(n1,2))
    X = np.vstack([X0, X1]) if len(X0) and len(X1) else np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = np.random.permutation(len(y))
    return X[perm], y[perm]

# ---------- Client definition (maintains same characteristics as federated.py) ----------
class Client:
    def __init__(self, cid):
        self.id = cid
        self.battery = np.clip(np.random.beta(2,5), 0.01, 1.0)  # fraction 0-1
        self.conn_type = np.random.choice(["free","paid"], p=[0.7,0.3])
        if self.conn_type == "free":
            self.bandwidth = np.random.uniform(0.5, 6.0)   # Mbps
            self.latency = np.random.uniform(60, 300)      # ms
            self.dropout_prob = np.random.uniform(0.12, 0.45)
        else:
            self.bandwidth = np.random.uniform(10.0, 100.0)
            self.latency = np.random.uniform(10, 120)
            self.dropout_prob = np.random.uniform(0.01, 0.08)
        dev_type = np.random.choice(["low","mid","high"], p=[0.6,0.32,0.08])
        if dev_type == "low":
            self.training_speed = np.random.uniform(0.6, 1.4)   # relative
            self.memory_gb = np.random.choice([1,2])
        elif dev_type == "mid":
            self.training_speed = np.random.uniform(2.0, 4.0)
            self.memory_gb = np.random.choice([3,4,6])
        else:
            self.training_speed = np.random.uniform(6.0, 12.0)
            self.memory_gb = np.random.choice([8,12,16])
        self.online_prob = np.clip(np.random.beta(2,3), 0.01, 0.99)
        n_samples = np.random.randint(20, 120)
        # Use same center_shift as federated.py
        center_shift = 0.5
        self.X, self.y = generate_client_data(n_samples=n_samples, center_shift=center_shift)
        self.last_seen_round = None
    
    def check_in(self):
        """Check if device is online and available to send data"""
        return np.random.rand() < self.online_prob and self.battery > 0.05
    
    def attempt_data_upload(self, current_time):
        """
        Simulate uploading data to server with potential failures
        In centralized learning, clients send raw data (not model updates)
        """
        # Calculate data size: each sample is 2 features (float64) + 1 label = ~24 bytes per sample
        data_size_mb = (len(self.y) * 24) / (1024 * 1024)
        
        # Upload time based on bandwidth
        upload_seconds = data_size_mb / (self.bandwidth / 8.0) if self.bandwidth > 0 else 1e6
        finish_time = current_time + (self.latency / 1000.0) + upload_seconds
        
        # Check for network failure during upload
        if np.random.rand() < self.dropout_prob:
            return {"status": "failed", "finish_time": None, "data": None}
        
        # Small battery drain from upload
        battery_drain = np.random.uniform(0.001, 0.005)
        if self.battery - battery_drain < 0.02:
            self.battery = max(0.0, self.battery - battery_drain)
            return {"status": "failed", "finish_time": None, "data": None}
        
        self.battery = max(0.0, self.battery - battery_drain)
        return {"status": "success", "finish_time": finish_time, "data": (self.X.copy(), self.y.copy())}
    
    def receive_new_data(self, n_new=5):
        """Receive new data after each round (same as federated.py)"""
        X_new, y_new = generate_client_data(n_samples=n_new, center_shift=0.5)
        self.X = np.vstack([self.X, X_new])
        self.y = np.concatenate([self.y, y_new])

# ---------- Centralized Server ----------
class CentralizedServer:
    def __init__(self, clients, checkpoint_path="centralized_checkpoint.pkl"):
        self.clients = clients
        self.checkpoint_path = checkpoint_path
        # Create server validation/test data (same as federated.py)
        X_server, y_server = generate_client_data(n_samples=800, center_shift=0.5)
        X_val, X_test, y_val, y_test = train_test_split(X_server, y_server, test_size=0.5, random_state=42)
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test
        # Initialize model (same skeleton as federated.py)
        self.global_params = self._init_skeleton(self.X_val, self.y_val)
        self._save_checkpoint()
    
    def _init_skeleton(self, X, y):
        """Initialize model with same parameters as federated.py"""
        params = np.zeros(3)
        lr = 0.2
        for _ in range(300):
            w, b = params[:-1], params[-1]
            probs = sigmoid(X.dot(w) + b)
            grad_w = X.T.dot(probs - y) / len(y)
            grad_b = np.mean(probs - y)
            params[:-1] -= lr * grad_w
            params[-1] -= lr * grad_b
        return params
    
    def _save_checkpoint(self):
        with open(self.checkpoint_path, "wb") as f:
            pickle.dump(self.global_params, f)
    
    def _load_checkpoint(self):
        with open(self.checkpoint_path, "rb") as f:
            return pickle.load(f)
    
    def select_clients(self, num_to_select, battery_threshold=0.1):
        """Select clients that are online and meet battery threshold"""
        checkins = [c for c in self.clients if c.check_in() and c.battery >= battery_threshold]
        if len(checkins) == 0:
            return [], []
        
        # Same selection logic as federated.py
        scores = np.array([ (c.battery * 0.35 + (c.bandwidth / 100.0) * 0.25 + (c.training_speed / 12.0) * 0.15 + 
                             (c.memory_gb / 16.0) * 0.15 + (0.1 if c.gpu else 0.0)) for c in checkins ])
        if np.any(scores <= 0):
            scores = scores - scores.min() + 1e-6
        probs = scores / scores.sum()
        
        if len(checkins) <= num_to_select:
            selected = checkins
            rejected = []
        else:
            chosen_idx = np.random.choice(len(checkins), size=num_to_select, replace=False, p=probs)
            selected = [checkins[i] for i in chosen_idx]
            rejected = [c for i,c in enumerate(checkins) if i not in chosen_idx]
        return selected, rejected
    
    def collect_data_from_clients(self, selected, current_time, reporting_window):
        """Collect data from selected clients (simulates data upload to server)"""
        successful_uploads = []
        for c in selected:
            result = c.attempt_data_upload(current_time)
            if result["status"] == "failed":
                continue
            finish_time = result["finish_time"]
            if finish_time is None or finish_time - current_time > reporting_window:
                # Late arrival or timeout
                continue
            successful_uploads.append(result["data"])
        return successful_uploads
    
    def train_centralized(self, data_batches, lr=0.3, epochs=3):
        """
        Train model centrally on collected data
        Uses same hyperparameters as federated.py for fair comparison
        """
        if len(data_batches) == 0:
            return self.global_params
        
        # Combine all client data into one central dataset
        X_combined = np.vstack([X for X, y in data_batches])
        y_combined = np.concatenate([y for X, y in data_batches])
        
        # Train on combined data (same epochs and lr as federated.py)
        self.global_params = centralized_sgd(self.global_params, X_combined, y_combined, lr=lr, epochs=epochs)
        return self.global_params
    
    def evaluate(self):
        val_acc = accuracy_score(self.y_val, predict(self.global_params, self.X_val))
        test_acc = accuracy_score(self.y_test, predict(self.global_params, self.X_test))
        return val_acc, test_acc

# ---------- Centralized Learning Simulation ----------
def run_centralized_simulation(num_clients=1000, clients_per_round=120, max_rounds=60,
                                desired_acc=0.88, reporting_window=30.0):
    """
    Run centralized learning simulation with same parameters as federated.py
    """
    clients = [Client(i) for i in range(num_clients)]
    server = CentralizedServer(clients)
    rounds_stats = []
    global_history = []
    
    for rnd in range(1, max_rounds+1):
        # Select clients (same logic as FL)
        selected, rejected = server.select_clients(num_to_select=clients_per_round, battery_threshold=0.08)
        
        print(f"Round {rnd}: {len(selected)} accepted, {len(rejected)} rejected (checked-in)")
        
        # Load checkpoint
        server.global_params = server._load_checkpoint()
        
        # Collect data from clients (centralized approach: clients send raw data)
        current_time = 0.0
        data_batches = server.collect_data_from_clients(selected, current_time, reporting_window)
        
        # Train centrally on collected data (same lr and epochs as federated.py)
        if len(data_batches) > 0:
            server.train_centralized(data_batches, lr=0.3, epochs=3)
        
        # Save checkpoint
        server._save_checkpoint()
        
        # Clients receive new data after each round (same as federated.py)
        for c in selected:
            c.receive_new_data(n_new=np.random.randint(2,8))
            c.last_seen_round = rnd
        
        # Battery regeneration for unused clients
        for c in clients:
            if c.last_seen_round != rnd:
                c.battery = min(1.0, c.battery + np.random.uniform(0.000, 0.004))
        
        # Evaluate model
        val_acc, test_acc = server.evaluate()
        rounds_stats.append({"round": rnd, "accepted": len(selected), "rejected": len(rejected),
                             "val_acc": val_acc, "test_acc": test_acc, "data_collected": len(data_batches)})
        global_history.append(server.global_params.copy())
        
        print(f"  data_collected={len(data_batches):3d}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")
        
        if val_acc >= desired_acc:
            print(f"Desired accuracy {desired_acc} reached at round {rnd}")
            break
    
    stats_df = pd.DataFrame(rounds_stats)
    return server, clients, stats_df, global_history

# ---------- Run the centralized simulation ----------
server, clients, stats_df, global_history = run_centralized_simulation(num_clients=1000, clients_per_round=120,
                                                                        max_rounds=1000, desired_acc=0.88,
                                                                        reporting_window=30.0)

# ---------- Plots and brief summaries ----------
plt.figure(figsize=(9,4))
plt.plot(stats_df['round'], stats_df['val_acc'], marker='o', label='val_acc')
plt.plot(stats_df['round'], stats_df['test_acc'], marker='x', label='test_acc')
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.title("Centralized Learning: Validation & Test Accuracy per Round")
plt.grid(True)
plt.legend()
plt.show()

# Show last 10 round stats
print("\nLast 10 rounds:")
print(stats_df.tail(10))

# Summary comparison info
print(f"\n{'='*60}")
print("CENTRALIZED LEARNING SUMMARY")
print(f"{'='*60}")
print(f"Total rounds completed: {len(stats_df)}")
print(f"Final validation accuracy: {stats_df['val_acc'].iloc[-1]:.4f}")
print(f"Final test accuracy: {stats_df['test_acc'].iloc[-1]:.4f}")
print(f"Total data collected across all rounds: {stats_df['data_collected'].sum()}")
print(f"Average clients per round: {stats_df['accepted'].mean():.1f}")
print(f"\nNote: In centralized learning, clients send raw data to server.")
print(f"Compare with federated.py where clients send only model parameters.")
