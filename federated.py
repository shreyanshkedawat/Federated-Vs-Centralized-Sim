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

import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pandas as pd
import os
from model import generate_samples_from_dataset, plot_generated, get_num_classes  # reuse model abstractions
DATASET = 'femnist'  # choose from: cifar10, cifar5, mnist, femnist
np.random.seed(42)

# Multi-class classification helpers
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

def local_update(params, X, y, lr=0.1, epochs=1, num_classes=62):
    """Multi-class softmax local update for federated learning."""
    params = params.copy()
    n_features = X.shape[1]
    W = params[:n_features * num_classes].reshape(n_features, num_classes)
    b = params[n_features * num_classes:]
    
    for _ in range(epochs):
        logits = X.dot(W) + b
        probs = softmax(logits)
        y_onehot = np.zeros((len(y), num_classes))
        y_onehot[np.arange(len(y)), y.astype(int)] = 1
        grad_logits = (probs - y_onehot) / len(y)
        grad_W = X.T.dot(grad_logits)
        grad_b = np.sum(grad_logits, axis=0)
        W -= lr * grad_W
        b -= lr * grad_b
    
    return np.concatenate([W.flatten(), b])

# ---------- Data generation ----------
def generate_client_data(n_samples=50, train=True):
    """Generate client data from selected dataset."""
    return generate_samples_from_dataset(dataset=DATASET, n_samples=n_samples, train=train)

# ---------- Client definition (follows profile: battery, conn type, compute, availability, local data) ----------
class Client:
    def __init__(self, cid, for_training):
        self.id = cid
        self.battery = np.clip(np.random.beta(1.3,2.2), 0.01, 1.0) * 100  # fraction 0-1 * 100
        # print(self.battery)
        self.conn_type = np.random.choice(["free","paid"], p=[0.7,0.3])
        if self.conn_type == "free":
            self.bandwidth = np.random.uniform(0.5, 6.0)   # Mbps
            self.latency = np.random.uniform(60, 300)      # ms
            self.dropout_prob = np.random.uniform(0.12, 0.45)
        else:
            self.bandwidth = np.random.uniform(10.0, 100.0)
            self.latency = np.random.uniform(10, 120)
            self.dropout_prob = np.random.uniform(0.01, 0.08)
        dev_type = np.random.choice(["low","mid","high"], p=[0.5,0.42,0.08])
        if dev_type == "low":
            # For training speed = 1.0, number of effective epoch = base_epoch, else < or > base_epoch
            self.training_speed = np.random.uniform(0.2, 0.8)   # relative
            self.memory_mb = np.random.choice([50,150])
        elif dev_type == "mid":
            self.training_speed = np.random.uniform(1, 3)
            self.memory_mb = np.random.choice([200,300,400])
        else:
            self.training_speed = np.random.uniform(5, 12)
            self.memory_mb = np.random.choice([450,650,850])
        self.online_prob = np.clip(np.random.beta(2,3), 0.01, 0.99)
        n_samples = np.random.randint(20, 120)
        self.X, self.y = generate_client_data(n_samples=n_samples, train = for_training)
        # Stats bookkeeping
        self.last_seen_round = None
        # print(self.id, end=" ")
    
    def check_in(self):
        # returns True if device checks in (online) at selection time
        return np.random.rand() < self.online_prob
    
    def receive_model_and_config(self, params, config):
        # For simulation we just accept the params and config; training will use config
        self.current_params = params.copy()
        self.current_config = config.copy()
    
    def simulate_training(self, current_time):
        # Simulate training duration and possibility of dropout/failure.
        # Use: effective_epochs (depends on training_speed), base_epoch_time scales with speed
        base_epoch_time = self.current_config.get("base_epoch_time", 5.0)  # seconds baseline
        base_epochs = self.current_config.get("local_epochs", 1)
        model_memory_req = self.current_config.get("model_memory_mb", 20*7)
        
        # Check if device has sufficient memory
        if self.memory_mb < model_memory_req:
            # Insufficient memory - training fails
            # print('error1')
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        
        # faster devices may effectively do more work in same time cap - but we cap epochs (Why? - Because we do not want Epoch/Fast Device bias)
        effective_epochs = int(np.clip(base_epochs * (self.training_speed), 1, 6))
        # Simulated compute time
        train_time = base_epoch_time * effective_epochs / (self.training_speed)
        # model size (simulated) in MB for upload
        model_size_mb = self.current_config.get("model_size_mb", 20)
        # upload speed convert Mbps 
        upload_seconds = model_size_mb / self.bandwidth
        # total time to finish and send
        finish_time = current_time + train_time + (self.latency / 1000.0) + upload_seconds
        # chance of dropout during training or upload
        if np.random.rand() < self.dropout_prob:
            # failed during round (device or network failure)
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        # decrease battery
        battery_drain = np.random.uniform(0.5, 3) * effective_epochs
        self.battery = max(0.0, self.battery - battery_drain)
        if self.battery<=15 and np.random.rand() < 0.5:
            # fails due to battery
            # print('error2')
            return {"status": "failed", "finish_time": None, "params": None, "n_samples": len(self.y)}
        # If reaches here, training completes successfully
        # Perform actual local update (deterministic given seed/state)
        updated_params = local_update(self.current_params, self.X, self.y, lr=self.current_config.get("lr", 0.1),
                                       epochs=effective_epochs, num_classes=62)
        return {"status": "success", "finish_time": finish_time, "params": updated_params, "n_samples": len(self.y)}
    
    def evaluate_model(self, params):
        # Evaluate given model parameters on client's local data
        # Returns accuracy and number of samples
        if len(self.y) == 0:
            return 0.0, 0
        predictions = predict_multiclass(params, self.X, num_classes=62)
        acc = accuracy_score(self.y, predictions)
        return acc, len(self.y)

# ---------- Server (holds checkpoint, selection logic, aggregation) ----------
class Server:
    def __init__(self, checkpoint_path="checkpoint.pkl", num_classes=None):
        self.checkpoint_path = checkpoint_path
        self.num_classes = num_classes or get_num_classes(DATASET)
        # Generate small dataset just for visualization and initialization
        X_init, y_init = generate_client_data(n_samples=200)
        os.makedirs('results', exist_ok=True)
        plot_generated(X_init, y_init)
        plt.savefig(f"results/federated_initial_samples_{DATASET}.png", dpi=120)
        # initialize global model (train a small skeleton on init data)
        # X_init is now (200, 3072) for FEMNIST, so params will be (3072*62 + 62 = 190526) for 62-class softmax
        self.global_params = self._init_skeleton(X_init, y_init)
        print(f"Initialized global model with {len(self.global_params)} parameters")
        self._save_checkpoint()
        # Communication cost tracking (in MB)
        self.total_download_mb = 0.0  # Server -> Clients (model distribution)
        self.total_upload_mb = 0.0    # Clients -> Server (parameter updates)
    
    def _init_skeleton(self, X, y):
        # Initialize params for multi-class softmax (3072 features × 62 classes + 62 biases = 190526)
        n_features = X.shape[1]
        params = np.random.randn(n_features * self.num_classes + self.num_classes) * 0.01
        lr = 0.01
        initial_steps = 5
        for _ in range(initial_steps):
            W = params[:n_features * self.num_classes].reshape(n_features, self.num_classes)
            b = params[n_features * self.num_classes:]
            logits = X.dot(W) + b
            probs = softmax(logits)
            y_onehot = np.zeros((len(y), self.num_classes))
            y_onehot[np.arange(len(y)), y.astype(int)] = 1
            grad_logits = (probs - y_onehot) / len(y)
            grad_W = X.T.dot(grad_logits)
            grad_b = np.sum(grad_logits, axis=0)
            W -= lr * grad_W
            b -= lr * grad_b
            params = np.concatenate([W.flatten(), b])
        return params
    
    def _save_checkpoint(self):
        # simulate persistent storage by pickle
        with open(self.checkpoint_path, "wb") as f:
            pickle.dump(self.global_params, f)
    
    def _load_checkpoint(self):
        with open(self.checkpoint_path, "rb") as f:
            return pickle.load(f)
    
    def select_clients(self, clients, num_to_select, battery_threshold=10, selection_bias=None):
        # Step 1: accept devices that check in and meet battery threshold
        checkins = [c for c in clients if c.check_in() and c.battery >= battery_threshold]
        # For fairness we may reject some devices explicitly (simulate "come back later")
        if len(checkins) == 0:
            return [], []
        # compute eligibility scores (blend battery, bandwidth, compute & memory)
        scores = np.array([ ((c.battery/100) * 0.40 + (c.bandwidth / 100.0) * 0.25 + (c.training_speed / 12.0) * 0.20 + 
                             (c.memory_mb / 850) * 0.15) for c in checkins ])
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
    
    def send_model_and_configuration(self, selected, global_model, config):
        # load checkpoint (Step 2) and send model + config to each selected client (Step 3)
        model_size_mb = config.get("model_size_mb", 20)
        for c in selected:
            c.receive_model_and_config(global_model, config)
            # Track download cost (server sends model to client)
            self.total_download_mb += model_size_mb
        return
    
    def aggregate_as_arrivals(self, arrivals, model_size_mb=20):
        # arrivals: list of tuples (arrival_time, n_samples, params)
        # FedAvg: weighted average of all client updates
        if len(arrivals) == 0:
            return
        
        # Sort by arrival time (for simulation realism)
        sorted_arrivals = sorted(arrivals, key=lambda x: x[0])
        
        # Standard FedAvg: weighted average of client parameters
        total_samples = sum(n_samples for _, n_samples, _ in sorted_arrivals)
        weighted_sum = np.zeros_like(self.global_params)
        
        for _ , n_samples, params in sorted_arrivals:
            weight = n_samples / total_samples
            weighted_sum += weight * params
            # Track upload cost (client sends parameters to server)
            self.total_upload_mb += model_size_mb
        
        self.global_params = weighted_sum
        return
    
    def evaluate_with_clients(self, eval_clients):
        # Perform weighted evaluation using a set of clients
        # Returns aggregated accuracy weighted by number of samples
        if len(eval_clients) == 0:
            return None
        
        total_samples = 0
        weighted_acc = 0.0
        
        for c in eval_clients:
            acc, n_samples = c.evaluate_model(self.global_params)
            weighted_acc += acc * n_samples
            total_samples += n_samples
        
        if total_samples == 0:
            return None
        
        return weighted_acc / total_samples

# ---------- Simulation driver following the FL@Scale steps ----------
def run_simulation(num_clients=1000, clients_per_round=120, max_rounds=60,
                   desired_acc=0.90, reporting_window=15.0, eval_clients_per_round=100, eval_interval=10,
                   patience=5):
    # reporting_window (seconds simulated) defines how long server waits for arrivals in a round
    # eval_interval: perform evaluation every N training rounds
    # eval_clients_per_round: number of clients to use for evaluation
    clients = [Client(i, for_training=True) for i in range(num_clients)]
    # Create a distinct pool of clients used only for evaluation
    eval_pool_offset = num_clients
    eval_pool_size = max(300, int(0.3 * num_clients))
    eval_pool = [Client(eval_pool_offset + i, False) for i in range(eval_pool_size)]
    server = Server()
    rounds_stats = []
    global_history = []
    last_eval_acc = None  # Track last evaluation accuracy for convergence check
    best_eval_acc = -np.inf
    eval_no_improve = 0
    
    for rnd in range(1, max_rounds+1):
        # -------- Step 1: Selection (devices check-in) --------
        selected, rejected = server.select_clients(clients, num_to_select=clients_per_round, battery_threshold=10)
        
        # Log selection counts and rejections
        print(f"Training Round {rnd}: {len(selected)} accepted, {len(rejected)} rejected")
        
        # -------- Step 2: Server loads checkpoint --------
        global_model = server._load_checkpoint()
        
        # -------- Step 3: Server sends model + config --------
        # Define configuration (hyperparams + time budget / deadline)
        config = {
            "local_epochs": 3,  # Increased from 1 for better local updates
            "lr": 0.05,
            "base_epoch_time": 5.0, # time taken for 1 epoch of training to complete done by a regular device
            "model_memory_mb": 20 * 7,  # max memory requirement in MB for model training, Unpacked. Usually 5-10 times the model_size
            "model_size_mb": 20,  # in MB, tiny model for logistic regression (actual size for logistic regression is way lower, assume another model whoose size is around 20 MB is used for training), used for upload time simulation
            "round_deadline": reporting_window  # seconds simulated
        }
        server.send_model_and_configuration(selected, global_model, config)
        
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
            server.aggregate_as_arrivals(arrivals) # aggregate model updates to global model as they arrive
        # -------- Step 6: Server writes checkpoint to persistent storage --------
        server._save_checkpoint()
        
        # -------- Post-round bookkeeping: send new data to selected clients and update their last_seen --------
        selected_ids = [c.id for c in selected]
        for c in selected:
            c.last_seen_round = rnd
        # small battery regeneration/decay for devices not selected
        for c in clients:
            if c.last_seen_round != rnd:
                # some devices may recharge slightly if not used
                c.battery = min(100.0, c.battery + np.random.uniform(0, 5))
        
        # Store training round stats (without evaluation)
        total_comm_mb = server.total_download_mb + server.total_upload_mb
        total_comm_gb = total_comm_mb / 1024.0
        download_pct = (server.total_download_mb / total_comm_mb * 100.0) if total_comm_mb > 0 else 0.0
        upload_pct = (server.total_upload_mb / total_comm_mb * 100.0) if total_comm_mb > 0 else 0.0

        rounds_stats.append({"round": rnd, "accepted": len(selected), "rejected": len(rejected),
                  "arrivals": len(arrivals), "client_eval_acc": None,
                  "total_comm_gb": total_comm_gb, "download_pct": download_pct, "upload_pct": upload_pct})
        global_history.append(server.global_params.copy())

        print(f"  arrivals={len(arrivals):3d}")
        
        # -------- Evaluation Round (every eval_interval training rounds) --------
        if rnd % eval_interval == 0:
            print(f"\n=== Evaluation Round after Training Round {rnd} ===")
            # Select clients from a separate evaluation pool to avoid data leakage
            eval_selected, eval_rejected = server.select_clients(
                eval_pool,
                num_to_select=eval_clients_per_round,
                battery_threshold=10,
            )
            print(f"Evaluation: {len(eval_selected)} clients selected, {len(eval_rejected)} rejected (from separate eval pool)")

            # Send current global model to evaluation clients
            eval_config = {
                "model_size_mb": 20,
                "round_deadline": reporting_window
            }
            server.send_model_and_configuration(eval_selected, server._load_checkpoint(), eval_config)

            # Simulate evaluation arrivals: clients evaluate the model locally and 'report' within deadline
            current_time = 0.0
            eval_arrivals = []  # (arrival_time, n_samples, accuracy)
            for c in eval_selected:
                # Simulate only network/latency time for sending result back
                finish_time = current_time + (c.latency / 1000.0)
                if finish_time - current_time <= reporting_window:
                    acc, n_samples = c.evaluate_model(server.global_params)
                    eval_arrivals.append((finish_time, n_samples, acc))

            # Aggregate weighted accuracy by arrivals
            if len(eval_arrivals) > 0:
                eval_arrivals = sorted(eval_arrivals, key=lambda x: x[0])
                total_samples = sum(n for _, n, _ in eval_arrivals)
                weighted_acc = sum(acc * n for _, n, acc in eval_arrivals) / total_samples if total_samples > 0 else None
                client_eval_acc = weighted_acc
            else:
                client_eval_acc = None

            # Update the last training round stats with evaluation results
            rounds_stats[-1]["client_eval_acc"] = client_eval_acc

            if client_eval_acc is not None:
                print(f"  Client-based eval_acc={client_eval_acc:.4f} (weighted by {len(eval_arrivals)} arrivals)")
                last_eval_acc = client_eval_acc
            else:
                print("  No eval arrivals within deadline.")
            print()

            # Check convergence based on client evaluation accuracy
            if client_eval_acc is not None and client_eval_acc >= desired_acc:
                print(f"Desired accuracy {desired_acc} reached at round {rnd} (client-based evaluation)")
                break

            # Early stopping for overfitting/no improvement based on evaluation accuracy
            if client_eval_acc is not None:
                if client_eval_acc > best_eval_acc:
                    best_eval_acc = client_eval_acc
                    eval_no_improve = 0
                else:
                    eval_no_improve += 1
                if eval_no_improve >= patience:
                    print(f"Early stopping: evaluation accuracy did not improve for {patience} evaluation rounds. Stopping at training round {rnd}.")
                    break
    
    stats_df = pd.DataFrame(rounds_stats)
    return server, clients, stats_df, global_history

# ---------- Run the simulation ----------
server, clients, stats_df, global_history = run_simulation(num_clients=1000, clients_per_round=120,
                                                           max_rounds=3000, desired_acc=0.70,
                                                           reporting_window=20.0, eval_clients_per_round=100,
                                                           eval_interval=10)
print(global_history[-1]) # global parameters after every round of federated learning.

# ---------- Communication Cost Summary ----------
total_comm_mb = (server.total_download_mb + server.total_upload_mb)
total_comm_gb = total_comm_mb / 1024.0
download_pct = (server.total_download_mb / total_comm_mb * 100.0) if total_comm_mb > 0 else 0.0
upload_pct = (server.total_upload_mb / total_comm_mb * 100.0) if total_comm_mb > 0 else 0.0
avg_per_round_gb = total_comm_gb / len(stats_df)

print(f"\n{'='*60}")
print(f"Communication Cost Summary:")
print(f"{'='*60}")
print(f"Total Communication Cost:            {total_comm_gb:.4f} GB")
print(f"Download Percentage of Total:        {download_pct:.2f}%")
print(f"Upload Percentage of Total:          {upload_pct:.2f}%")
print(f"Average per Round:                   {avg_per_round_gb:.4f} GB")
print(f"{'='*60}\n")

# ---------- Plots and brief summaries ----------
# Filter to only rounds with evaluation data
eval_stats = stats_df[stats_df['client_eval_acc'].notna()].copy()

# Accuracy vs Training Rounds
plt.figure(figsize=(12, 7))
plt.subplot(2,2,1)
if len(eval_stats) > 0 and eval_stats['client_eval_acc'].notna().any():
    plt.plot(eval_stats['round'], eval_stats['client_eval_acc'], marker='o', label='Client eval_acc (weighted)', linewidth=2, markersize=3, color='blue')
plt.xlabel("Training Round")
plt.ylabel("Accuracy")
plt.title("Client-Based Accuracy (Evaluated every 10 rounds)")
plt.grid(True)
plt.legend()

# Communication cost plot
plt.subplot(2,2,2)
plt.plot(stats_df['round'], stats_df['total_comm_gb'], marker='o', color='purple', linewidth=2, markersize=3)
plt.xlabel("Training Round")
plt.ylabel("Cumulative Communication Cost (GB)")
plt.title("Total Communication Cost Over Time")
plt.grid(True)

# Accuracy vs Communication Cost plot
plt.subplot(2,2,3)
if len(eval_stats) > 0 and eval_stats['client_eval_acc'].notna().any():
    plt.plot(eval_stats['total_comm_gb'], eval_stats['client_eval_acc'], marker='o', 
             linewidth=2, markersize=3, color='darkgreen')
    plt.xlabel("Total Communication Cost (GB)", fontsize=12)
    plt.ylabel("Client Evaluation Accuracy", fontsize=12)
    plt.title("Accuracy vs Communication Cost")
    plt.grid(True)

# Summary panel: total communication + final evaluation accuracy
plt.subplot(2,2,4)
plt.axis('off')
final_eval_acc = None
if len(eval_stats) > 0 and eval_stats['client_eval_acc'].notna().any():
    final_eval_acc = float(eval_stats['client_eval_acc'].iloc[-1])
summary_lines = [
    f"Model: Softmax Regression (linear)",
    f"Dataset: {DATASET}",
    f"Clients: {len(clients)} | Rounds: {len(stats_df)}",
    f"Total Upload (GB): {server.total_upload_mb/1024.0:.4f}",
    f"Total Download (GB): {server.total_download_mb/1024.0:.4f}",
    f"Total Communication (GB): {total_comm_gb:.4f}",
    f"Avg per Round (GB): {avg_per_round_gb:.4f}",
    f"Final Eval Accuracy: {final_eval_acc:.4f}" if final_eval_acc is not None else "Final Eval Accuracy: N/A",
]
plt.text(0.02, 0.98, "\n".join(summary_lines), va='top', ha='left', fontsize=12, family='monospace')
plt.tight_layout()

# Save plots
import os
os.makedirs('results', exist_ok=True)
plt.savefig('results/federated_learning_plots.png', dpi=300, bbox_inches='tight')
print(f"\nSaved plots to: results/federated_learning_plots.png")
plt.show()

# Save statistics to CSV
stats_df.to_csv('results/federated_stats.csv', index=False)
print(f"Saved statistics to: results/federated_stats.csv")

# Show last 10 round stats
print("\nLast 10 rounds:")
print(stats_df.tail(10))