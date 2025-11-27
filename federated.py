# Federated Learning Simulation faithful to FL@Scale diagram (semi-synchronous: selection/configuration/reporting
# with asynchronous aggregation within a round)
#
# - 1000 clients (mobiles) with heterogeneity: battery, connection (free/paid + strength), compute
# - Server loads checkpoint, selects clients (accept/reject), sends model+config
# - Clients train locally, may fail/dropout, have deadlines
# - Clients send only model parameters (weights + bias). Server aggregates updates as they arrive (asynchronous within round)
# - Server saves checkpoint at end of round and clients receive new data after each round
# - Stops when desired validation accuracy reached or max rounds
#
# NOTE: This is a simulation for educational/research use. Times are simulated (not wall-clock sleeps).
# The code builds on a simple logistic model (2D input => binary classification).

import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pandas as pd
np.random.seed(42)

# ---------- Utility functions & simple logistic model ----------
def sigmoid(x): 
    return 1 / (1 + np.exp(-x))

def predict_proba(params, X):
    w, b = params[:-1], params[-1]
    return sigmoid(X.dot(w) + b)

def predict(params, X):
    return (predict_proba(params, X) >= 0.5).astype(int)

def local_sgd(params, X, y, lr=0.1, epochs=1):
    # simple SGD-like batch updates for reproducibility
    params = params.copy()
    w, b = params[:-1], params[-1]
    for _ in range(epochs):
        probs = sigmoid(X.dot(w) + b)
        grad_w = X.T.dot(probs - y) / max(1, len(y))
        grad_b = np.mean(probs - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return np.concatenate([w, np.array([b])])

# ---------- Data generation ----------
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

# ---------- Client definition (follows profile: battery, conn type, compute, availability, local data) ----------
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
            self.gpu = False
        elif dev_type == "mid":
            self.training_speed = np.random.uniform(2.0, 4.0)
            self.memory_gb = np.random.choice([3,4,6])
            self.gpu = False
        else:
            self.training_speed = np.random.uniform(6.0, 12.0)
            self.memory_gb = np.random.choice([8,12,16])
            self.gpu = True
        self.online_prob = np.clip(np.random.beta(2,3), 0.01, 0.99)
        n_samples = np.random.randint(20, 120)
        center_shift = np.random.uniform(0.2, 1.2)
        self.X, self.y = generate_client_data(n_samples=n_samples, center_shift=center_shift)
        # Stats bookkeeping
        self.last_seen_round = None
    
    def check_in(self):
        # returns True if device checks in (online) at selection time
        return np.random.rand() < self.online_prob and self.battery > 0.05
    
    def receive_model_and_config(self, params, config):
        # For simulation we just accept the params and config; training will use config
        self.current_params = params.copy()
        self.current_config = config.copy()
    
    def simulate_training(self, current_time):
        # Simulate training duration and possibility of dropout/failure.
        # Use: effective_epochs (depends on training_speed), base_epoch_time scales with speed
        base_epoch_time = self.current_config.get("base_epoch_time", 5.0)  # seconds baseline
        base_epochs = self.current_config.get("local_epochs", 1)
        model_memory_req = self.current_config.get("model_memory_mb", 100) / 1024.0  # Convert MB to GB
        
        # Check if device has sufficient memory
        if self.memory_gb < model_memory_req:
            # Insufficient memory - training fails
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        
        # faster devices may effectively do more work in same time cap - but we cap epochs
        effective_epochs = int(np.clip(base_epochs * (self.training_speed / 2.0), 1, 6))
        # GPU acceleration: GPUs are 2-4x faster for training
        gpu_speedup = np.random.uniform(2.0, 4.0) if self.gpu else 1.0
        # Simulated compute time
        train_time = base_epoch_time * effective_epochs / (self.training_speed * gpu_speedup)
        # model size (simulated) in MB for upload
        model_size_mb = self.current_config.get("model_size_mb", 0.001)
        # upload speed convert Mbps -> MB/s
        upload_seconds = model_size_mb / (self.bandwidth / 8.0) if self.bandwidth > 0 else 1e6
        # total time to finish and send
        finish_time = current_time + train_time + (self.latency / 1000.0) + upload_seconds
        # chance of dropout during training or upload
        if np.random.rand() < self.dropout_prob:
            # failed during round (device or network failure)
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        # battery may deplete during heavy work -> fail (GPU drains more battery)
        base_drain = np.random.uniform(0.005, 0.03) * effective_epochs
        battery_drain = base_drain * (1.5 if self.gpu else 1.0)  # GPU uses 50% more battery
        if self.battery - battery_drain < 0.02 and np.random.rand() < 0.5:
            # fails due to battery
            self.battery = max(0.0, self.battery - battery_drain)
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        # If reaches here, training completes successfully
        # Perform actual local update (deterministic given seed/state)
        updated_params = local_sgd(self.current_params, self.X, self.y, lr=self.current_config.get("lr", 0.1),
                                   epochs=effective_epochs)
        # decrease battery
        self.battery = max(0.0, self.battery - battery_drain)
        return {"status": "success", "finish_time": finish_time, "params": updated_params, "n_samples": len(self.y)}
    
    def receive_new_data(self, n_new=5):
        X_new, y_new = generate_client_data(n_samples=n_new, center_shift=np.random.uniform(0.2,1.2))
        self.X = np.vstack([self.X, X_new])
        self.y = np.concatenate([self.y, y_new])

# ---------- Server (holds checkpoint, selection logic, aggregation) ----------
class Server:
    def __init__(self, clients, checkpoint_path="checkpoint.pkl"):
        self.clients = clients
        self.checkpoint_path = checkpoint_path
        # create server data and validation/test split
        X_server, y_server = generate_client_data(n_samples=800, center_shift=0.2)
        X_val, X_test, y_val, y_test = train_test_split(X_server, y_server, test_size=0.5, random_state=42)
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test
        # initialize global model (train a small skeleton on val subset)
        self.global_params = self._init_skeleton(self.X_val, self.y_val)
        self._save_checkpoint()
    
    def _init_skeleton(self, X, y):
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
        # simulate persistent storage by pickle
        with open(self.checkpoint_path, "wb") as f:
            pickle.dump(self.global_params, f)
    
    def _load_checkpoint(self):
        with open(self.checkpoint_path, "rb") as f:
            return pickle.load(f)
    
    def select_clients(self, num_to_select, battery_threshold=0.1, selection_bias=None):
        # Step 1: accept devices that check in and meet battery threshold
        checkins = [c for c in self.clients if c.check_in() and c.battery >= battery_threshold]
        # For fairness we may reject some devices explicitly (simulate "come back later")
        if len(checkins) == 0:
            return [], []
        # compute eligibility scores (blend battery, bandwidth, compute, memory, GPU)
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
    
    def configure_and_send(self, selected, config):
        # load checkpoint (Step 2) and send model + config to each selected client (Step 3)
        global_model = self._load_checkpoint()
        for c in selected:
            c.receive_model_and_config(global_model, config)
        return global_model
    
    def aggregate_as_arrivals(self, arrivals, initial_weight=None):
        # arrivals: list of tuples (arrival_time, n_samples, params)
        # We sort by arrival_time and incrementally update global_params
        if initial_weight is None:
            initial_weight = len(self.y_val)
        if len(arrivals) == 0:
            return self.global_params
        agg = self.global_params.copy()
        total_w = initial_weight
        for atime, n_samples, params in sorted(arrivals, key=lambda x: x[0]):
            agg = (total_w * agg + n_samples * params) / (total_w + n_samples)
            total_w += n_samples
        self.global_params = agg
        return agg
    
    def evaluate(self):
        val_acc = accuracy_score(self.y_val, predict(self.global_params, self.X_val))
        test_acc = accuracy_score(self.y_test, predict(self.global_params, self.X_test))
        return val_acc, test_acc

# ---------- Simulation driver following the FL@Scale steps ----------
def run_simulation(num_clients=1000, clients_per_round=120, max_rounds=60,
                   desired_acc=0.90, reporting_window=30.0):
    # reporting_window (seconds simulated) defines how long server waits for arrivals in a round
    clients = [Client(i) for i in range(num_clients)]
    server = Server(clients)
    rounds_stats = []
    global_history = []
    
    for rnd in range(1, max_rounds+1):
        # -------- Step 1: Selection (devices check-in) --------
        selected, rejected = server.select_clients(num_to_select=clients_per_round, battery_threshold=0.08)
        
        # Log selection counts and rejections
        print(f"Round {rnd}: {len(selected)} accepted, {len(rejected)} rejected (checked-in)")
        
        # -------- Step 2: Server loads checkpoint --------
        global_model = server._load_checkpoint()
        
        # -------- Step 3: Server sends model + config --------
        # Define configuration (hyperparams + time budget / deadline)
        config = {
            "local_epochs": 1,
            "lr": 0.12,
            "base_epoch_time": 5.0,
            "model_size_mb": 0.01,   # tiny model for logistic params; used for upload time sim
            "model_memory_mb": 100,  # memory requirement in MB for model training
            "round_deadline": reporting_window  # seconds simulated
        }
        server.configure_and_send(selected, config)
        
        # -------- Step 4: Clients perform local training (possibly failing) --------
        current_time = 0.0  # simulated time mark at start of round
        arrivals = []  # will collect (arrival_time, n_samples, params) for successful clients
        for c in selected:
            result = c.simulate_training(current_time=current_time)
            if result["status"] == "failed":
                # mark failure (device or network) -> like the bomb in the diagram
                # do NOT include late or failed updates
                continue
            finish_time = result["finish_time"]
            # Step 4 cont: If client finishes after round_deadline -> considered late and may be ignored
            if finish_time is None or finish_time - current_time > config["round_deadline"]:
                # late arrival (server may drop or keep; FL@Scale typically ignores late arrivals for that round)
                continue
            # otherwise, successful arrival within reporting window
            arrivals.append((finish_time, result["n_samples"], result["params"]))
        
        # -------- Step 5: Reporting & Asynchronous Aggregation (apply updates as they arrive) --------
        # We aggregate as arrivals sorted by finish_time (asynchronous within the round)
        if len(arrivals) > 0:
            server.aggregate_as_arrivals(arrivals, initial_weight=len(server.y_val))
        # -------- Step 6: Server writes checkpoint to persistent storage --------
        server._save_checkpoint()
        
        # -------- Post-round bookkeeping: send new data to selected clients and update their last_seen --------
        for c in selected:
            c.receive_new_data(n_new=np.random.randint(2,8))
            c.last_seen_round = rnd
        # small battery regeneration/decay for devices not selected
        for c in clients:
            if c.last_seen_round != rnd:
                # some devices may recharge slightly if not used
                c.battery = min(1.0, c.battery + np.random.uniform(0.000, 0.004))
        
        # Evaluate global model
        val_acc, test_acc = server.evaluate()
        rounds_stats.append({"round": rnd, "accepted": len(selected), "rejected": len(rejected),
                             "val_acc": val_acc, "test_acc": test_acc, "arrivals": len(arrivals)})
        global_history.append(server.global_params.copy())
        
        print(f"  arrivals={len(arrivals):3d}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}")
        
        if val_acc >= desired_acc:
            print(f"Desired accuracy {desired_acc} reached at round {rnd}")
            break
    
    stats_df = pd.DataFrame(rounds_stats)
    return server, clients, stats_df, global_history

# ---------- Run the simulation ----------
server, clients, stats_df, global_history = run_simulation(num_clients=1000, clients_per_round=120,
                                                           max_rounds=60, desired_acc=0.88,
                                                           reporting_window=30.0)

# ---------- Plots and brief summaries ----------
plt.figure(figsize=(9,4))
plt.plot(stats_df['round'], stats_df['val_acc'], marker='o', label='val_acc')
plt.plot(stats_df['round'], stats_df['test_acc'], marker='x', label='test_acc')
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.title("FL@Scale-like simulation: Validation & Test Accuracy per Round")
plt.grid(True)
plt.legend()
plt.show()

# Show last 10 round stats
stats_df.tail(10)
