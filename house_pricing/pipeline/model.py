
from typing import Any

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from ML_HW_2.house_pricing.pipeline.config import Model
from torch import nn
from ML_HW_2.house_pricing.pipeline.dnn import PyTorchDNN
from xgboost import XGBRegressor

def get_model(model: Model) -> Any:
    if model['name'] == 'LinearRegression':
        return LinearRegression(**model['parameters'])
    if model['name'] == 'Ridge':
        return Ridge(**model['parameters'])
    if model['name'] == 'Lasso':
        return Lasso(**model['parameters'])
    if model['name'] == 'ElasticNet':
        return ElasticNet(**model['parameters'])
    if model['name'] == 'KNN':
        return KNeighborsRegressor(**model['parameters'])
    if model['name'] == 'DecisionTreeRegressor':
        return DecisionTreeRegressor(**model['parameters'])
    if model['name'] == 'RandomForestRegressor':
        return RandomForestRegressor(**model['parameters'])
    if model["name"] == "CatBoostRegressor":
        params = model["parameters"].copy()
        if "cat_features" in params:
            params["cat_features"] = tuple(params["cat_features"])
        return CatBoostRegressor(**params)
    if model["name"] == 'XGBRegressor':
        return XGBRegressor(**model['parameters'])
    if model['name'] == 'dnn':
        return PyTorchDNN(**model['parameters'], loss_fn=nn.MSELoss(), optim_name=model['optimizer']['name'], optim_params=model['optimizer']['parameters'])

    raise Exception('Unknown model')
