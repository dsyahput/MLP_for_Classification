import torch
import torch.nn as nn


class ClassificationModel(nn.Module):
    """Neural network model for classification tasks."""

    def __init__(self, input_size, num_classes, hidden_layers=[32, 16, 8], activation="relu", task="multiclass"):
        """
        Initialize the classification model.

        Args:
            input_size (int): Number of input features
            num_classes (int): Number of classes for classification
            hidden_layers (list): List of hidden layer sizes
            activation (str): Activation function ('relu', 'sigmoid', 'tanh')
            task (str): Type of classification task: 'binary' or 'multiclass'
        """
        super(ClassificationModel, self).__init__()

        if not isinstance(hidden_layers, list):
            hidden_layers = [hidden_layers]

        self.task = task
        self.layers = nn.ModuleList()

        # Input layer
        self.layers.append(nn.Linear(input_size, hidden_layers[0]))

        # Hidden layers
        for i in range(len(hidden_layers) - 1):
            self.layers.append(nn.Linear(hidden_layers[i], hidden_layers[i + 1]))

        # Output layer
        if task == "binary":
            self.layers.append(nn.Linear(hidden_layers[-1], 1))  # single output neuron
        elif task == "multiclass":
            self.layers.append(nn.Linear(hidden_layers[-1], num_classes))  # output = num_classes
        else:
            raise ValueError("task must be either 'binary' or 'multiclass'")

        # Hidden activation
        if activation == "sigmoid":
            self.activation = nn.Sigmoid()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation function: {activation}. Please choose from 'sigmoid', 'relu', or 'tanh'.")

    def forward(self, x):
        """Forward pass through the network."""
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))

        # Output logits (tanpa aktivasi, supaya kompatibel dengan BCEWithLogitsLoss / CrossEntropyLoss)
        x = self.layers[-1](x)

        return x