import torch
import joblib
import numpy as np


class ClassificationPredictor:
    """Class for making predictions with a trained classification model."""
    
    def __init__(self, model_path, scaler_x_path, task="multiclass", num_classes=None):
        """
        Initialize the predictor with paths to the model and feature scaler.
        
        Args:
            model_path: Path to the saved model file
            scaler_x_path: Path to the saved feature scaler
            task: "binary" or "multiclass"
            num_classes: Number of classes (needed for multiclass)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Load scaler
        self.scaler_X = joblib.load(scaler_x_path)
        
        self.task = task
        self.num_classes = num_classes
        
        # Set model to evaluation mode
        if hasattr(self.model, "eval"):
            self.model.eval()
    
    def initialize_model_from_state(self, input_size, num_classes, hidden_layers=[64, 32], activation="relu"):
        """Initialize model from state dict (used when loaded state instead of full model)."""
        from utils.model import ClassificationModel
        self.model = ClassificationModel(
            input_size=input_size,
            num_classes=num_classes,
            hidden_layers=hidden_layers,
            activation=activation,
            task=self.task
        ).to(self.device)
        self.model.load_state_dict(self.model_state)
        self.model.eval()
    
    def predict(self, features):
        """
        Make predictions for new data.
        
        Args:
            features: Numpy array or DataFrame of features (unscaled)
            
        Returns:
            Tuple: (predicted_labels, predicted_probs)
        """
        # Convert to numpy if needed
        if hasattr(features, "values"):
            features = features.values
        
        # Scale features
        features_scaled = self.scaler_X.transform(features)
        
        # Convert to tensor
        features_tensor = torch.FloatTensor(features_scaled).to(self.device)
        
        # Make predictions
        with torch.no_grad():
            logits = self.model(features_tensor).cpu()
            
            if self.task == "binary":
                probs = torch.sigmoid(logits).numpy().flatten()
                preds = (probs > 0.5).astype(int)
            elif self.task == "multiclass":
                probs = torch.softmax(logits, dim=1).numpy()
                preds = np.argmax(probs, axis=1)
            else:
                raise ValueError("Unsupported task type. Use 'binary' or 'multiclass'.")
        
        return preds, probs