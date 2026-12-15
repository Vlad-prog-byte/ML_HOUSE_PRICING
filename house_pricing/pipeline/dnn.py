import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import validate_data, check_is_fitted


from typing import Any

class PyTorchDNN(RegressorMixin, BaseEstimator):
    def make_optim(self, optim_name: str, optim_params: dict[str, Any], model) -> None:
        self.optim_name = optim_name
        if optim_name == 'SGD':
            return torch.optim.SGD(params=model.parameters(), **optim_params)
        if optim_name == 'AdamW':
            return torch.optim.AdamW(params=model.parameters(), **optim_params)
        if optim_name == 'RMSprop':
            return torch.optim.RMSprop(params=model.parameters(), **optim_params)
        raise Exception('unknown optim')

    def __init__(self,
            seed: int,
            epochs: int,
            batch_size: int,
            loss_fn: nn.MSELoss,
            optim_name: str,
            optim_params: dict[str, Any],
            hidden_layers: list[dict[str, Any]],
        ):
        super().__init__()
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.optim_name = optim_name
        self.optim_params = optim_params
        self.loss_fn = loss_fn
        self.hidden_layers = hidden_layers

    def create_function_activation(self, hidden_layer: dict[str, Any]):
        if hidden_layer.get('activation_name') is None:
            return nn.ReLU()
        if hidden_layer['activation_name'] == 'Relu':
            return nn.ReLU()
        if hidden_layer['activation_name'] == 'Sigmoid':
            return nn.Sigmoid()
        if hidden_layer['activation_name'] == 'LeakyReLU':
            return nn.LeakyReLU(**hidden_layer.get("activation_params", {}))
        if hidden_layer['activation_name'] == 'Tanh':
            return nn.Tanh()
        if hidden_layer['activation_name'] == 'Softmax':
            return nn.Softmax(**hidden_layer.get("activation_params", {}))
        raise Exception('Unknown function activation')

    def create_model(self, X: pd.DataFrame) -> nn.Sequential:
        layers = []
        in_features = X.shape[1]
        for hidden_layer in self.hidden_layers:
            units = hidden_layer['units']
            layers.append(nn.Linear(in_features, out_features=units))
            if hidden_layer.get('batch_norm', False):
                layers.append(nn.BatchNorm1d(num_features=units))

            layers.append(self.create_function_activation(hidden_layer))

            if hidden_layer.get("dropout", 0) > 0:
                layers.append(nn.Dropout(hidden_layer["dropout"]))
            in_features = units

        layers.append(nn.Linear(in_features, 1))
        return nn.Sequential(*layers)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame, validation_data: Any | None = None):
        self.train_losses = []
        if validation_data is not None:
            self.val_losses = []
            X_val, y_val = validation_data

        X, y = validate_data(self, X, y)
        self.losses = []
        torch.manual_seed(self.seed)
        self.model_ = self.create_model(X)

        X_train_dnn = torch.as_tensor(X, dtype=torch.float32)
        y_train_dnn = torch.as_tensor(y, dtype=torch.float32)

        generator=torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            dataset=TensorDataset(X_train_dnn, y_train_dnn),
            shuffle=True,
            batch_size=self.batch_size,
            generator=generator
        )

        self.optim_ = self.make_optim(self.optim_name, self.optim_params, self.model_)

        self.model_.train()
        for _ in range(self.epochs):
            losses_for_epoch = 0
            samples_for_epoch = 0
            for batch_data, batch_targets in train_loader:
                #compute prediction
                y_pred = self.model_(batch_data).flatten()
                #compute loss
                loss = self.loss_fn(y_pred, batch_targets.float())
                batch_size = len(batch_data)
                losses_for_epoch += loss.item() * batch_size
                samples_for_epoch += batch_size
                #update parameters
                loss.backward()
                self.optim_.step()
                self.optim_.zero_grad()
            self.train_losses.append(losses_for_epoch / samples_for_epoch)
            if validation_data is not None:
                with torch.no_grad():
                    X_val = torch.as_tensor(X_val, dtype=torch.float32)
                    y_val_pred = self.model_(X_val).flatten()
                    y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32)
                    val_loss = self.loss_fn(y_val_pred, y_val_tensor)
                    self.val_losses.append(val_loss.item())
        return self

    def predict(self, X: pd.DataFrame):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        self.model_.eval()
        with torch.no_grad():
            X_train_dnn = torch.as_tensor(X, dtype=torch.float32)
            y_pred = self.model_(X_train_dnn).flatten()
            return y_pred.cpu().numpy()