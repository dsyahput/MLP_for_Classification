import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
import os
import joblib
import yaml
from utils.model import ClassificationModel
from utils.tracker import BestEpochTracker


class ClassificationTrainer:
    """Class for training and evaluating classification models.""" 
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self.device = torch.device("cpu")

        torch.manual_seed(42)

        self.model = None
        self.optimizer = None
        self.criterion = None
        self.scaler_X = StandardScaler()
        self.train_losses = []
        self.test_losses = []
        self.epoch_tracker = None

        self.task = self.config["model"].get("task", "multiclass")
        self.num_classes = self.config["data"]["num_classes"]

    def _load_config(self, config_path):
        with open(config_path, "r") as file:
            return yaml.safe_load(file)
    
    def load_data(self):
        data_path = self.config["data"]["path"]
        target_column = self.config["data"]["target_column"]
        test_size = self.config["data"]["test_size"]

        data = pd.read_csv(data_path)
        X = data.drop(target_column, axis=1).values
        y = data[target_column].values

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        self.X_train_scaled = self.scaler_X.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler_X.transform(self.X_test)

        # Convert ke tensor
        self.X_train_tensor = torch.FloatTensor(self.X_train_scaled).to(self.device)
        self.X_test_tensor = torch.FloatTensor(self.X_test_scaled).to(self.device)

        if self.task == "binary":
            self.y_train_tensor = torch.FloatTensor(self.y_train).unsqueeze(1).to(self.device)
            self.y_test_tensor = torch.FloatTensor(self.y_test).unsqueeze(1).to(self.device)
        else:  # multiclass
            self.y_train_tensor = torch.LongTensor(self.y_train).to(self.device)
            self.y_test_tensor = torch.LongTensor(self.y_test).to(self.device)
        
    def setup_model(self):
        hidden_layers = self.config["model"]["hidden_layers"]
        activation = self.config["model"]["activation"]
        learning_rate = self.config["training"]["learning_rate"]

        input_size = self.X_train_scaled.shape[1]
        self.model = ClassificationModel(input_size, self.num_classes, hidden_layers, activation, self.task).to(self.device)

        if self.task == "binary":
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        patience = self.config["training"].get("patience", None)
        self.epoch_tracker = BestEpochTracker(self.model, patience)
        
    def train(self):
        """Train the model based on the configuration."""
        # Get training parameters
        num_epochs = self.config['training']['num_epochs']
        batch_size = self.config['training']['batch_size']
        
        # Calculate number of batches
        n_samples = len(self.X_train_tensor)
        n_batches = n_samples // batch_size
        if n_samples % batch_size != 0:
            n_batches += 1
        
        print(f"\nStarting training for {num_epochs} epochs with batch size {batch_size}")
        
        # Training loop
        for epoch in range(num_epochs):
            self.model.train()
            train_loss = 0.0
            
            # Mini-batch training
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min(start_idx + batch_size, n_samples)
                
                batch_X = self.X_train_tensor[start_idx:end_idx]
                batch_y = self.y_train_tensor[start_idx:end_idx]
                
                # Forward pass
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                # Backward and optimize
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item() * (end_idx - start_idx)
            
            # Calculate average loss for the epoch
            train_loss /= n_samples
            self.train_losses.append(train_loss)
            
            # Evaluate on test set
            test_loss = self.evaluate()
            self.test_losses.append(test_loss)
            
            # Track the best epoch
            is_best = self.epoch_tracker.update(epoch, test_loss)
            best_marker = " (Best)" if is_best else ""
            
            # Print progress
            if (epoch + 1) % 100 == 0 or is_best:
                print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, '
                      f'Test Loss: {test_loss:.6f}{best_marker}')
            
            # Check for early stopping
            if self.epoch_tracker.stop_training:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Save last model state before restoring the best one
        self.last_model_state = {key: value.cpu().clone() for key, value in 
                                self.model.state_dict().items()}
        print(f"Saved last model state from epoch {epoch+1}")
                
        # Restore the best model
        self.epoch_tracker.restore_best_model()
        best_info = self.epoch_tracker.get_best_info()
        print(f"\nTraining completed. Best epoch: {best_info['epoch']} with loss: {best_info['loss']:.4f}")
        
        return best_info
    
    def evaluate(self):
        """Evaluate the model on the test set."""
        self.model.eval()
        with torch.no_grad():
            test_outputs = self.model(self.X_test_tensor)
            test_loss = self.criterion(test_outputs, self.y_test_tensor).item()
        return test_loss
        
    def final_evaluation(self):
        """Perform final evaluation of the classification model and calculate metrics."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.X_test_tensor).cpu()

            if self.task == "binary":
                # Sigmoid + threshold 0.5
                probs = torch.sigmoid(logits).numpy().flatten()
                y_pred = (probs > 0.5).astype(int)
            elif self.task == "multiclass":
                # Softmax + argmax
                probs = torch.softmax(logits, dim=1).numpy()
                y_pred = np.argmax(probs, axis=1)
            else:
                raise ValueError("Unsupported task type. Use 'binary' or 'multiclass'.")

            y_true = self.y_test_tensor.cpu().numpy().flatten()

            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
            recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

            return {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "y_pred": y_pred,
                "y_true": y_true,
            }

        
    def save_model(self, results_dir=None):
        """Save the model, scalers, and results."""
        if results_dir is None:
            base_dir = "results"
            os.makedirs(base_dir, exist_ok=True)

            # Cari nomor direktori berikutnya
            existing_dirs = [
                d for d in os.listdir(base_dir)
                if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("model_")
            ]
            numbers = []
            for d in existing_dirs:
                try:
                    number = int(d.split("_")[1])
                    numbers.append(number)
                except (IndexError, ValueError):
                    continue
            next_number = max(numbers, default=0) + 1
            results_dir = os.path.join(base_dir, f"model_{next_number}")

        os.makedirs(results_dir, exist_ok=True)

        # Save best model
        best_model_dir = os.path.join(results_dir, "best_model")
        os.makedirs(best_model_dir, exist_ok=True)

        # Restore best model first
        self.epoch_tracker.restore_best_model()
        best_info = self.epoch_tracker.get_best_info()
        print(f"Restored model from best epoch: {best_info['epoch']} with loss: {best_info['loss']:.4f}")

        # Save best model
        torch.save(self.model.state_dict(), os.path.join(best_model_dir, "model_weights.pth"))
        torch.save(self.model, os.path.join(best_model_dir, "model_full.pth"))

        # Save traced best model for production
        example_input = torch.randn(1, self.X_train_scaled.shape[1]).to(self.device)
        traced_model = torch.jit.trace(self.model, example_input)
        traced_model.save(os.path.join(best_model_dir, "model_libtorch.pt"))

        # Export best model to ONNX
        onnx_path = os.path.join(best_model_dir, "model.onnx")
        torch.onnx.export(
            self.model,
            example_input,
            onnx_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=11,
        )

        # Save last model state if available
        if hasattr(self, "last_model_state"):
            last_model_dir = os.path.join(results_dir, "last_model")
            os.makedirs(last_model_dir, exist_ok=True)

            # Restore last model state
            self.model.load_state_dict(self.last_model_state)

            # Save last model
            torch.save(self.model.state_dict(), os.path.join(last_model_dir, "model_weights.pth"))
            torch.save(self.model, os.path.join(last_model_dir, "model_full.pth"))

            # Save traced last model for production
            traced_model = torch.jit.trace(self.model, example_input)
            traced_model.save(os.path.join(last_model_dir, "model_libtorch.pt"))

            # Export last model to ONNX
            onnx_path_last = os.path.join(last_model_dir, "model.onnx")
            torch.onnx.export(
                self.model,
                example_input,
                onnx_path_last,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=11,
            )
            print(f"- ONNX model (last) exported to: {onnx_path_last}")

        # Save scaler_X (fitur saja, bukan target)
        joblib.dump(self.scaler_X, os.path.join(results_dir, "scaler_X.pkl"))
        with open(os.path.join(results_dir, "scaler_X.txt"), "w") as f:
            mean_str = ",".join([f"{x:.8f}" for x in self.scaler_X.mean_])
            scale_str = ",".join([f"{x:.8f}" for x in self.scaler_X.scale_])
            f.write(mean_str + "\n" + scale_str + "\n")

        # Save configuration
        with open(os.path.join(results_dir, "config.yaml"), "w") as f:
            yaml.dump(self.config, f)

        # Save training history
        history = {
            "train_losses": self.train_losses,
            "test_losses": self.test_losses,
            "best_epoch": self.epoch_tracker.get_best_info(),
        }
        joblib.dump(history, os.path.join(results_dir, "training_history.pkl"))

        # Restore best model for further use
        self.epoch_tracker.restore_best_model()

        print(f"\nModel and results saved to: {results_dir}")
        print(f"- Best model saved in: {best_model_dir}")
        if hasattr(self, "last_model_state"):
            print(f"- Last model saved in: {last_model_dir}")

        return results_dir

    
    def plot_training_curve(self, save_path=None):
        """Plot the training and validation loss curves."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label="Training Loss")
        plt.plot(self.test_losses, label="Validation Loss")

        # Mark the best epoch
        best_epoch = self.epoch_tracker.best_epoch
        plt.axvline(x=best_epoch, color="r", linestyle="--", alpha=0.5, label=f"Best Epoch: {best_epoch+1}")

        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True)

        if save_path:
            plt.savefig(save_path)
        plt.show()

        
    def plot_confusion_matrix(self, save_path=None):
        """Plot confusion matrix for classification tasks."""
        # Get predictions
        eval_results = self.final_evaluation()
        y_true = eval_results['y_true']
        y_pred = eval_results['y_pred']

        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")

        if save_path:
            plt.savefig(save_path)
        plt.show()
            
    def save_metrics(self, results_dir=None):
        """Save evaluation metrics for classification tasks to a text file."""
        if results_dir is None:
            results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)

        eval_results = self.final_evaluation()
        y_true = eval_results["y_true"]
        y_pred = eval_results["y_pred"]

        # Compute metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        print("\nFinal Model Evaluation:")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")

        # Save to file
        metrics_path = os.path.join(results_dir, "evaluation_metrics.txt")
        with open(metrics_path, "w") as f:
            f.write("Final Model Evaluation Metrics:\n")
            f.write(f"Accuracy : {accuracy:.6f}\n")
            f.write(f"Precision: {precision:.6f}\n")
            f.write(f"Recall   : {recall:.6f}\n")
            f.write(f"F1-score : {f1:.6f}\n")
            f.write("\nDetailed Classification Report:\n")
            f.write(classification_report(y_true, y_pred, zero_division=0))

        print(f"\nMetrics saved to {metrics_path}")