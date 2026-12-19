## Цель
Попробовать  StackingRegressor на основе Ridge

## Подбор гипперпараметров

* Config

```json
{
    "model": {
        "name": "StackingRegressor",
        "parameters": {
            "fit_intercept": true
        },
        "models": [
            {
                "model": {
                    "name": "dnn",
                    "parameters": {
                        "seed": 42,
                        "batch_size": 70,
                        "epochs": 120,
                        "hidden_layers": [
                            {
                                "units": 256,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                }
                            },
                            {
                                "units": 64,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                }
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 160,
                                "dropout": 0.1,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 64,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 64,
                                "activation_name": "Sigmoid"
                            }
                        ]
                    },
                    "optimizer": {
                        "name": "SGD",
                        "parameters": {
                            "lr": 0.003,
                            "nesterov": true,
                            "momentum": 0.4
                        }
                    }
                },
                "features_steps": [
                    {
                        "name": "SimpleFiller",
                        "columns": [
                            {
                                "column_name": "Electrical",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "MSZoning",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "BsmtFinSF1",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtUnfSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "KitchenQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Functional",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageArea",
                                "strategy": "median"
                            },
                            {
                                "column_name": "SaleType",
                                "strategy": "most_frequent"
                            }
                        ]
                    },
                    {
                        "name": "BldgTypeTransformer"
                    },
                    {
                        "name": "FoundationTransformer"
                    },
                    {
                        "name": "GarageTypeTransformer"
                    },
                    {
                        "name": "ExterCondTransformer"
                    },
                    {
                        "name": "HeatingQCTransformer"
                    },
                    {
                        "name": "ExterQualTransformer"
                    },
                    {
                        "name": "KitchenQualTransformer"
                    },
                    {
                        "name": "ElectricalTransformer"
                    },
                    {
                        "name": "FunctionalTransformer"
                    },
                    {
                        "name": "SaleTypeTransformer"
                    },
                    {
                        "name": "SaleConditionTransformer"
                    },
                    {
                        "name": "FillNANTransformers",
                        "columns": [
                            {
                                "columns": [
                                    "MasVnrType",
                                    "BsmtQual",
                                    "BsmtExposure",
                                    "BsmtFinType1",
                                    "BsmtFinType2",
                                    "FireplaceQu",
                                    "GarageType",
                                    "GarageFinish"
                                ]
                            }
                        ]
                    },
                    {
                        "name": "KNNFiller",
                        "columns": [
                            {
                                "column_target": "MasVnrArea",
                                "columns_to_matrix": [
                                    "GrLivArea",
                                    "GarageArea",
                                    "GarageCars",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "BsmtFinSF1",
                                    "Fireplaces"
                                ],
                                "n_neighbors": 5
                            },
                            {
                                "column_target": "LotFrontage",
                                "columns_to_matrix": [
                                    "1stFlrSF",
                                    "LotArea",
                                    "GrLivArea",
                                    "TotalBsmtSF",
                                    "Fireplaces",
                                    "GarageArea",
                                    "GarageCars"
                                ],
                                "n_neighbors": 5
                            }
                        ]
                    },
                    {
                        "name": "NewFieldsTransformer"
                    }
                ],
                "numeric_columns": [
                    "LotFrontage",
                    "LotArea",
                    "OverallQual",
                    "OverallCond",
                    "YearRemodAdd",
                    "MasVnrArea",
                    "ExterQual",
                    "ExterCond",
                    "BsmtFinSF1",
                    "BsmtUnfSF",
                    "HeatingQC",
                    "1stFlrSF",
                    "GrLivArea",
                    "KitchenQual",
                    "TotRmsAbvGrd",
                    "Fireplaces",
                    "GarageArea",
                    "WoodDeckSF",
                    "OpenPorchSF",
                    "AgeHouse",
                    "AgeFromRemodel",
                    "TotalBath"
                ],
                "categorical_columns": [
                    "MSZoning",
                    "LotShape",
                    "LandContour",
                    "LotConfig",
                    "LandSlope",
                    "BldgType",
                    "HouseStyle",
                    "RoofStyle",
                    "MasVnrType",
                    "Foundation",
                    "BsmtQual",
                    "BsmtFinType1",
                    "Heating",
                    "CentralAir",
                    "Electrical",
                    "Functional",
                    "FireplaceQu",
                    "GarageType",
                    "GarageFinish",
                    "SaleType",
                    "SaleCondition",
                    "MSSubClass",
                    "HaveGarage",
                    "HaveBasement"
                ]
            },
            {
                "model": {
                    "name": "CatBoostRegressor",
                    "parameters": {
                        "random_state": 42,
                        "cat_features": [
                            "MSZoning",
                            "LotShape",
                            "LandContour",
                            "LotConfig",
                            "LandSlope",
                            "BldgType",
                            "HouseStyle",
                            "RoofStyle",
                            "Exterior1st",
                            "Exterior2nd",
                            "MasVnrType",
                            "Foundation",
                            "BsmtQual",
                            "BsmtExposure",
                            "BsmtFinType1",
                            "Heating",
                            "CentralAir",
                            "Electrical",
                            "FireplaceQu",
                            "GarageType",
                            "PoolQC",
                            "GarageFinish",
                            "SaleType",
                            "SaleCondition",
                            "MSSubClass",
                            "HaveGarage",
                            "HaveBasement"
                        ],
                        "loss_function": "RMSE",
                        "eval_metric": "RMSE",
                        "grow_policy": "Lossguide",
                        "reg_lambda": 3,
                        "num_leaves": 24,
                        "n_estimators": 120,
                        "min_child_samples": 9,
                        "max_depth": 10,
                        "eta": 0.1
                    }
                },
                "features_steps": [
                    {
                        "name": "SimpleFiller",
                        "columns": [
                            {
                                "column_name": "MSZoning",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Exterior1st",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Exterior2nd",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "BsmtFinSF1",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtFinSF2",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtUnfSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "TotalBsmtSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtFullBath",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtHalfBath",
                                "strategy": "median"
                            },
                            {
                                "column_name": "KitchenQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Functional",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageArea",
                                "strategy": "median"
                            },
                            {
                                "column_name": "GarageQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageCond",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "SaleType",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Electrical",
                                "strategy": "most_frequent"
                            }
                        ]
                    },
                    {
                        "name": "BldgTypeTransformer"
                    },
                    {
                        "name": "FoundationTransformer"
                    },
                    {
                        "name": "GarageTypeTransformer"
                    },
                    {
                        "name": "ExterCondTransformer"
                    },
                    {
                        "name": "HeatingQCTransformer"
                    },
                    {
                        "name": "ExterQualTransformer"
                    },
                    {
                        "name": "KitchenQualTransformer"
                    },
                    {
                        "name": "ElectricalTransformer"
                    },
                    {
                        "name": "FunctionalTransformer"
                    },
                    {
                        "name": "SaleTypeTransformer"
                    },
                    {
                        "name": "SaleConditionTransformer"
                    },
                    {
                        "name": "NewFieldsTransformer"
                    },
                    {
                        "name": "FillNANTransformers",
                        "columns": [
                            {
                                "columns": [
                                    "MasVnrType",
                                    "BsmtQual",
                                    "BsmtCond",
                                    "BsmtExposure",
                                    "BsmtFinType1",
                                    "BsmtFinType2",
                                    "FireplaceQu",
                                    "GarageType",
                                    "GarageFinish",
                                    "PoolQC",
                                    "Fence"
                                ]
                            }
                        ]
                    },
                    {
                        "name": "KNNFiller",
                        "columns": [
                            {
                                "column_target": "MasVnrArea",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "LotFrontage",
                                "columns_to_matrix": [
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "GarageYrBlt",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ],
                                "round_value": 0
                            }
                        ]
                    }
                ],
                "numeric_columns": [
                    "LotFrontage",
                    "LotArea",
                    "OverallQual",
                    "OverallCond",
                    "YearRemodAdd",
                    "MasVnrArea",
                    "ExterQual",
                    "ExterCond",
                    "BsmtFinSF1",
                    "BsmtUnfSF",
                    "TotalBsmtSF",
                    "HeatingQC",
                    "1stFlrSF",
                    "GrLivArea",
                    "KitchenQual",
                    "TotRmsAbvGrd",
                    "Fireplaces",
                    "GarageYrBlt",
                    "GarageArea",
                    "WoodDeckSF",
                    "OpenPorchSF",
                    "AgeHouse",
                    "AgeFromRemodel",
                    "TotalBath",
                    "PoolArea"
                ],
                "categorical_columns": [
                    "MSZoning",
                    "LotShape",
                    "LandContour",
                    "LotConfig",
                    "LandSlope",
                    "BldgType",
                    "HouseStyle",
                    "RoofStyle",
                    "Exterior1st",
                    "Exterior2nd",
                    "MasVnrType",
                    "Foundation",
                    "BsmtQual",
                    "BsmtExposure",
                    "BsmtFinType1",
                    "Heating",
                    "CentralAir",
                    "Electrical",
                    "FireplaceQu",
                    "GarageType",
                    "PoolQC",
                    "GarageFinish",
                    "SaleType",
                    "SaleCondition",
                    "MSSubClass",
                    "HaveGarage",
                    "HaveBasement"
                ]
            },
            {
                "model": {
                    "name": "LinearRegression",
                    "parameters": {}
                },
                "features_steps": [
                    {
                        "name": "SimpleFiller",
                        "columns": [
                            {
                                "column_name": "Electrical",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "MSZoning",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "BsmtFinSF1",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtUnfSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "KitchenQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Functional",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageArea",
                                "strategy": "median"
                            },
                            {
                                "column_name": "SaleType",
                                "strategy": "most_frequent"
                            }
                        ]
                    },
                    {
                        "name": "BldgTypeTransformer"
                    },
                    {
                        "name": "FoundationTransformer"
                    },
                    {
                        "name": "GarageTypeTransformer"
                    },
                    {
                        "name": "ExterCondTransformer"
                    },
                    {
                        "name": "HeatingQCTransformer"
                    },
                    {
                        "name": "ExterQualTransformer"
                    },
                    {
                        "name": "KitchenQualTransformer"
                    },
                    {
                        "name": "ElectricalTransformer"
                    },
                    {
                        "name": "FunctionalTransformer"
                    },
                    {
                        "name": "SaleTypeTransformer"
                    },
                    {
                        "name": "SaleConditionTransformer"
                    },
                    {
                        "name": "FillNANTransformers",
                        "columns": [
                            {
                                "columns": [
                                    "MasVnrType",
                                    "BsmtQual",
                                    "BsmtExposure",
                                    "BsmtFinType1",
                                    "BsmtFinType2",
                                    "FireplaceQu",
                                    "GarageType",
                                    "GarageFinish"
                                ]
                            }
                        ]
                    },
                    {
                        "name": "KNNFiller",
                        "columns": [
                            {
                                "column_target": "MasVnrArea",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "LotFrontage",
                                "columns_to_matrix": [
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "GarageYrBlt",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ],
                                "round_value": 0
                            }
                        ]
                    },
                    {
                        "name": "NewFieldsTransformer"
                    }
                ],
                "numeric_columns": [
                    "LotFrontage",
                    "LotArea",
                    "OverallQual",
                    "OverallCond",
                    "YearRemodAdd",
                    "MasVnrArea",
                    "ExterQual",
                    "ExterCond",
                    "BsmtFinSF1",
                    "BsmtUnfSF",
                    "HeatingQC",
                    "1stFlrSF",
                    "GrLivArea",
                    "KitchenQual",
                    "TotRmsAbvGrd",
                    "Fireplaces",
                    "GarageArea",
                    "WoodDeckSF",
                    "OpenPorchSF",
                    "AgeHouse",
                    "AgeFromRemodel",
                    "TotalBath"
                ],
                "categorical_columns": [
                    "MSZoning",
                    "LotShape",
                    "LandContour",
                    "LotConfig",
                    "LandSlope",
                    "BldgType",
                    "HouseStyle",
                    "RoofStyle",
                    "MasVnrType",
                    "Foundation",
                    "BsmtQual",
                    "BsmtExposure",
                    "BsmtFinType1",
                    "BsmtFinType2",
                    "Heating",
                    "CentralAir",
                    "Electrical",
                    "Functional",
                    "FireplaceQu",
                    "GarageType",
                    "GarageFinish",
                    "SaleType",
                    "SaleCondition",
                    "MSSubClass",
                    "HaveGarage",
                    "HaveBasement"
                ]
            }
        ]
    },
    "cv": {
        "name": "KFold",
        "parameters": {
            "n_splits": 3,
            "random_state": 42,
            "shuffle": true
        }
    },
    "search": {
        "name": "GridSearchCV",
        "verbose": 2,
        "file_name": "stacking_search.csv",
        "params_grid": {
            "final_estimator__ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]
        }
    }
}
```

*  Результат


|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                100    |         -0.143556 |        0.0240599 |                 1 |
|                                 10    |         -0.148256 |        0.0212489 |                 2 |
|                                  1    |         -0.150354 |        0.0199789 |                 3 |
|                                  0.1  |         -0.150607 |        0.0198206 |                 4 |
|                                  0.01 |         -0.150632 |        0.0198044 |                 5 |
|                               1000    |         -0.18389  |        0.0184867 |                 6 |


Попробуем поискать в районе 10 и 100

```
        "params_grid": {
            "final_estimator__ridge__alpha": [50, 80, 120, 150]
        }
```

|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                    80 |         -0.143534 |        0.0240157 |                 1 |
|                                   120 |         -0.143798 |        0.0240082 |                 2 |
|                                    50 |         -0.144198 |        0.0236012 |                 3 |
|                                   150 |         -0.144433 |        0.0238303 |                 4 |


Пробуем еще одни гипперпараметры

```
        "params_grid": {
            "final_estimator__ridge__alpha": [70, 80, 90, 130]
        }
```


|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                    90 |         -0.143511 |        0.0240531 |                 1 |
|                                    80 |         -0.143534 |        0.0240157 |                 2 |
|                                    70 |         -0.143639 |        0.0239377 |                 3 |
|                                   130 |         -0.143979 |        0.0239591 |                 4 |

* Я взял ridge_alpha 80  и  количество эпох 200. Kaggle показал 0.12551

* Напоследок я хочу попробовать оставить только две модели: CatBoost и DNN

```json
    "params_grid": {
            "final_estimator__ridge__alpha": [0.1, 10, 100, 1000]
    }
```

|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                 100   |         -0.13926  |        0.0208104 |                 1 |
|                                  10   |         -0.14105  |        0.020682  |                 2 |
|                                   0.1 |         -0.143222 |        0.0203751 |                 3 |
|                                1000   |         -0.194168 |        0.0191747 |                 4 |

*  Попробоу в районе 100

```json
    "params_grid": {
        "final_estimator__ridge__alpha": [40, 80, 20, 150]
    }
```


|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                    80 |         -0.139008 |        0.0207865 |                 1 |
|                                    40 |         -0.139209 |        0.0207586 |                 2 |
|                                    20 |         -0.140057 |        0.0207442 |                 3 |
|                                   150 |         -0.140525 |        0.0208656 |                 4 |


* В районе 80

```json
"params_grid": {
    "final_estimator__ridge__alpha": [90, 80, 70, 50]
}
```

|   param_final_estimator__ridge__alpha |   mean_test_score |   std_test_score |   rank_test_score |
|--------------------------------------:|------------------:|-----------------:|------------------:|
|                                    70 |         -0.138954 |        0.0207761 |                 1 |
|                                    80 |         -0.139008 |        0.0207865 |                 2 |
|                                    50 |         -0.139036 |        0.0207618 |                 3 |
|                                    90 |         -0.139112 |        0.0207982 |                 4 |

Kaggle: 0.12539

## Результаты

Лучшей моделью оказалась StackingRegressor с двумя подмоделями: DNN и  CatBoost. Количество эпох 200 и ridge_alpha = 80


```json
{
    "model": {
        "name": "StackingRegressor",
        "parameters": {
            "fit_intercept": true,
            "alpha": 80.0
        },
        "models": [
            {
                "model": {
                    "name": "dnn",
                    "parameters": {
                        "seed": 42,
                        "batch_size": 70,
                        "epochs": 200,
                        "hidden_layers": [
                            {
                                "units": 256,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                }
                            },
                            {
                                "units": 64,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                }
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 160,
                                "dropout": 0.1,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 128,
                                "dropout": 0.2,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 64,
                                "activation_name": "LeakyReLU",
                                "activation_params": {
                                    "negative_slope": 0.9
                                },
                                "batch_norm": true
                            },
                            {
                                "units": 64,
                                "activation_name": "Sigmoid"
                            }
                        ]
                    },
                    "optimizer": {
                        "name": "SGD",
                        "parameters": {
                            "lr": 0.003,
                            "nesterov": true,
                            "momentum": 0.4
                        }
                    }
                },
                "features_steps": [
                    {
                        "name": "SimpleFiller",
                        "columns": [
                            {
                                "column_name": "Electrical",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "MSZoning",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "BsmtFinSF1",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtUnfSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "KitchenQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Functional",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageArea",
                                "strategy": "median"
                            },
                            {
                                "column_name": "SaleType",
                                "strategy": "most_frequent"
                            }
                        ]
                    },
                    {
                        "name": "BldgTypeTransformer"
                    },
                    {
                        "name": "FoundationTransformer"
                    },
                    {
                        "name": "GarageTypeTransformer"
                    },
                    {
                        "name": "ExterCondTransformer"
                    },
                    {
                        "name": "HeatingQCTransformer"
                    },
                    {
                        "name": "ExterQualTransformer"
                    },
                    {
                        "name": "KitchenQualTransformer"
                    },
                    {
                        "name": "ElectricalTransformer"
                    },
                    {
                        "name": "FunctionalTransformer"
                    },
                    {
                        "name": "SaleTypeTransformer"
                    },
                    {
                        "name": "SaleConditionTransformer"
                    },
                    {
                        "name": "FillNANTransformers",
                        "columns": [
                            {
                                "columns": [
                                    "MasVnrType",
                                    "BsmtQual",
                                    "BsmtExposure",
                                    "BsmtFinType1",
                                    "BsmtFinType2",
                                    "FireplaceQu",
                                    "GarageType",
                                    "GarageFinish"
                                ]
                            }
                        ]
                    },
                    {
                        "name": "KNNFiller",
                        "columns": [
                            {
                                "column_target": "MasVnrArea",
                                "columns_to_matrix": [
                                    "GrLivArea",
                                    "GarageArea",
                                    "GarageCars",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "BsmtFinSF1",
                                    "Fireplaces"
                                ],
                                "n_neighbors": 5
                            },
                            {
                                "column_target": "LotFrontage",
                                "columns_to_matrix": [
                                    "1stFlrSF",
                                    "LotArea",
                                    "GrLivArea",
                                    "TotalBsmtSF",
                                    "Fireplaces",
                                    "GarageArea",
                                    "GarageCars"
                                ],
                                "n_neighbors": 5
                            }
                        ]
                    },
                    {
                        "name": "NewFieldsTransformer"
                    }
                ],
                "numeric_columns": [
                    "LotFrontage",
                    "LotArea",
                    "OverallQual",
                    "OverallCond",
                    "YearRemodAdd",
                    "MasVnrArea",
                    "ExterQual",
                    "ExterCond",
                    "BsmtFinSF1",
                    "BsmtUnfSF",
                    "HeatingQC",
                    "1stFlrSF",
                    "GrLivArea",
                    "KitchenQual",
                    "TotRmsAbvGrd",
                    "Fireplaces",
                    "GarageArea",
                    "WoodDeckSF",
                    "OpenPorchSF",
                    "AgeHouse",
                    "AgeFromRemodel",
                    "TotalBath"
                ],
                "categorical_columns": [
                    "MSZoning",
                    "LotShape",
                    "LandContour",
                    "LotConfig",
                    "LandSlope",
                    "BldgType",
                    "HouseStyle",
                    "RoofStyle",
                    "MasVnrType",
                    "Foundation",
                    "BsmtQual",
                    "BsmtFinType1",
                    "Heating",
                    "CentralAir",
                    "Electrical",
                    "Functional",
                    "FireplaceQu",
                    "GarageType",
                    "GarageFinish",
                    "SaleType",
                    "SaleCondition",
                    "MSSubClass",
                    "HaveGarage",
                    "HaveBasement"
                ]
            },
            {
                "model": {
                    "name": "CatBoostRegressor",
                    "parameters": {
                        "random_state": 42,
                        "cat_features": [
                            "MSZoning",
                            "LotShape",
                            "LandContour",
                            "LotConfig",
                            "LandSlope",
                            "BldgType",
                            "HouseStyle",
                            "RoofStyle",
                            "Exterior1st",
                            "Exterior2nd",
                            "MasVnrType",
                            "Foundation",
                            "BsmtQual",
                            "BsmtExposure",
                            "BsmtFinType1",
                            "Heating",
                            "CentralAir",
                            "Electrical",
                            "FireplaceQu",
                            "GarageType",
                            "PoolQC",
                            "GarageFinish",
                            "SaleType",
                            "SaleCondition",
                            "MSSubClass",
                            "HaveGarage",
                            "HaveBasement"
                        ],
                        "loss_function": "RMSE",
                        "eval_metric": "RMSE",
                        "grow_policy": "Lossguide",
                        "reg_lambda": 3,
                        "num_leaves": 24,
                        "n_estimators": 120,
                        "min_child_samples": 9,
                        "max_depth": 10,
                        "eta": 0.1
                    }
                },
                "features_steps": [
                    {
                        "name": "SimpleFiller",
                        "columns": [
                            {
                                "column_name": "MSZoning",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Exterior1st",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Exterior2nd",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "BsmtFinSF1",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtFinSF2",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtUnfSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "TotalBsmtSF",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtFullBath",
                                "strategy": "median"
                            },
                            {
                                "column_name": "BsmtHalfBath",
                                "strategy": "median"
                            },
                            {
                                "column_name": "KitchenQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Functional",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageArea",
                                "strategy": "median"
                            },
                            {
                                "column_name": "GarageQual",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "GarageCond",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "SaleType",
                                "strategy": "most_frequent"
                            },
                            {
                                "column_name": "Electrical",
                                "strategy": "most_frequent"
                            }
                        ]
                    },
                    {
                        "name": "BldgTypeTransformer"
                    },
                    {
                        "name": "FoundationTransformer"
                    },
                    {
                        "name": "GarageTypeTransformer"
                    },
                    {
                        "name": "ExterCondTransformer"
                    },
                    {
                        "name": "HeatingQCTransformer"
                    },
                    {
                        "name": "ExterQualTransformer"
                    },
                    {
                        "name": "KitchenQualTransformer"
                    },
                    {
                        "name": "ElectricalTransformer"
                    },
                    {
                        "name": "FunctionalTransformer"
                    },
                    {
                        "name": "SaleTypeTransformer"
                    },
                    {
                        "name": "SaleConditionTransformer"
                    },
                    {
                        "name": "NewFieldsTransformer"
                    },
                    {
                        "name": "FillNANTransformers",
                        "columns": [
                            {
                                "columns": [
                                    "MasVnrType",
                                    "BsmtQual",
                                    "BsmtCond",
                                    "BsmtExposure",
                                    "BsmtFinType1",
                                    "BsmtFinType2",
                                    "FireplaceQu",
                                    "GarageType",
                                    "GarageFinish",
                                    "PoolQC",
                                    "Fence"
                                ]
                            }
                        ]
                    },
                    {
                        "name": "KNNFiller",
                        "columns": [
                            {
                                "column_target": "MasVnrArea",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "LotFrontage",
                                "columns_to_matrix": [
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ]
                            },
                            {
                                "column_target": "GarageYrBlt",
                                "columns_to_matrix": [
                                    "LotFrontage",
                                    "LotArea",
                                    "MasVnrArea",
                                    "BsmtFinSF1",
                                    "BsmtFinSF2",
                                    "BsmtUnfSF",
                                    "TotalBsmtSF",
                                    "1stFlrSF",
                                    "2ndFlrSF",
                                    "LowQualFinSF",
                                    "GrLivArea",
                                    "Fireplaces",
                                    "GarageCars",
                                    "GarageArea",
                                    "WoodDeckSF",
                                    "OpenPorchSF",
                                    "EnclosedPorch",
                                    "3SsnPorch",
                                    "ScreenPorch",
                                    "PoolArea",
                                    "MiscVal"
                                ],
                                "round_value": 0
                            }
                        ]
                    }
                ],
                "numeric_columns": [
                    "LotFrontage",
                    "LotArea",
                    "OverallQual",
                    "OverallCond",
                    "YearRemodAdd",
                    "MasVnrArea",
                    "ExterQual",
                    "ExterCond",
                    "BsmtFinSF1",
                    "BsmtUnfSF",
                    "TotalBsmtSF",
                    "HeatingQC",
                    "1stFlrSF",
                    "GrLivArea",
                    "KitchenQual",
                    "TotRmsAbvGrd",
                    "Fireplaces",
                    "GarageYrBlt",
                    "GarageArea",
                    "WoodDeckSF",
                    "OpenPorchSF",
                    "AgeHouse",
                    "AgeFromRemodel",
                    "TotalBath",
                    "PoolArea"
                ],
                "categorical_columns": [
                    "MSZoning",
                    "LotShape",
                    "LandContour",
                    "LotConfig",
                    "LandSlope",
                    "BldgType",
                    "HouseStyle",
                    "RoofStyle",
                    "Exterior1st",
                    "Exterior2nd",
                    "MasVnrType",
                    "Foundation",
                    "BsmtQual",
                    "BsmtExposure",
                    "BsmtFinType1",
                    "Heating",
                    "CentralAir",
                    "Electrical",
                    "FireplaceQu",
                    "GarageType",
                    "PoolQC",
                    "GarageFinish",
                    "SaleType",
                    "SaleCondition",
                    "MSSubClass",
                    "HaveGarage",
                    "HaveBasement"
                ]
            }
        ]
    }
}

```

* Kaggle: 0.12539.
* локально средняя ошибка: 0.138954
