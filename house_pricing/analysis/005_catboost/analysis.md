## Цель
Обучить CatBoost

## 1) Первая попытка

###  Config

```json
{{
    "model": {
        "name": "CatBoostRegressor",
        "parameters": {
            "random_state": 42,
            "cat_features": [
                "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
                "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
                "MasVnrType", "Foundation", "BsmtQual", "BsmtExposure",
                "BsmtFinType1", "Heating", "CentralAir",
                "Electrical", "FireplaceQu", "GarageType", "PoolQC",
                "GarageFinish", "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
            ],
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "grow_policy": "Lossguide"
        }
    },
    "features_steps": [
        {
            "name": "SimpleFiller",
            "columns": [
                {"column_name":"MSZoning", "strategy":"most_frequent"},
                {"column_name":"Exterior1st", "strategy":"most_frequent"},
                {"column_name":"Exterior2nd", "strategy":"most_frequent"},
                {"column_name":"BsmtFinSF1", "strategy":"median"},
                {"column_name":"BsmtFinSF2", "strategy":"median"},
                {"column_name":"BsmtUnfSF", "strategy":"median"},
                {"column_name":"TotalBsmtSF", "strategy":"median"},
                {"column_name":"BsmtFullBath", "strategy":"median"},
                {"column_name":"BsmtHalfBath", "strategy":"median"},
                {"column_name":"KitchenQual", "strategy":"most_frequent"},
                {"column_name":"Functional", "strategy":"most_frequent"},
                {"column_name":"GarageArea", "strategy":"median"},
                {"column_name":"GarageQual", "strategy":"most_frequent"},
                {"column_name":"GarageCond", "strategy":"most_frequent"},
                {"column_name":"SaleType", "strategy":"most_frequent"},
                {"column_name":"Electrical", "strategy":"most_frequent"}
            ]
        },
        {"name": "BldgTypeTransformer"},
        {"name": "FoundationTransformer"},
        {"name": "GarageTypeTransformer"},
        {"name": "ExterCondTransformer"},
        {"name": "HeatingQCTransformer"},
        {"name": "ExterQualTransformer"},
        {"name": "KitchenQualTransformer"},
        {"name": "ElectricalTransformer"},
        {"name": "FunctionalTransformer"},
        {"name": "SaleTypeTransformer"},
        {"name": "SaleConditionTransformer"},
        {"name": "NewFieldsTransformer"},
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
                        "LotFrontage", "LotArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ]
                },
                {
                    "column_target": "LotFrontage",
                    "columns_to_matrix": [
                        "LotArea", "MasVnrArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ]
                },
                {
                    "column_target": "GarageYrBlt",
                    "columns_to_matrix": [
                        "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ],
                    "round_value": 0
                }
            ]
        }


    ],
    "numeric_columns": [
        "LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "TotalBsmtSF",
        "HeatingQC", "1stFlrSF", "GrLivArea", "KitchenQual",
        "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse", "AgeFromRemodel",
        "TotalBath", "PoolArea"
    ],
    "categorical_columns": [
        "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtExposure",
        "BsmtFinType1", "Heating", "CentralAir",
        "Electrical", "FireplaceQu", "GarageType", "PoolQC",
        "GarageFinish", "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
    ],
    "search": {
        "name": "RandomizedSearchCV",
        "file_name": "CatBoostRegressor.csv",
        "random_state": 42,
        "n_iter": 60,
        "verbose": 1,
        "param_distributions": {
            "regressor__CatBoostRegressor__n_estimators": [30, 60, 120, 180],
            "regressor__CatBoostRegressor__eta": [0.3, 0.1, 0.6, 0.9],
            "regressor__CatBoostRegressor__max_depth": [6, 10, 16],
            "regressor__CatBoostRegressor__num_leaves": [6, 12, 24],
            "regressor__CatBoostRegressor__reg_lambda": [3, 9, 27],
            "regressor__CatBoostRegressor__min_child_samples": [10, 15, 9]
        }
    },
    "cv": {
        "name": "KFold",
        "parameters": {
            "n_splits": 5,
            "random_state": 42,
            "shuffle": true
        }
    }
}
```


### Результат

|   param_regressor__CatBoostRegressor__reg_lambda |   param_regressor__CatBoostRegressor__num_leaves |   param_regressor__CatBoostRegressor__n_estimators |   param_regressor__CatBoostRegressor__min_child_samples |   param_regressor__CatBoostRegressor__max_depth |   param_regressor__CatBoostRegressor__eta |   mean_test_score |   std_test_score |   rank_test_score |
|-------------------------------------------------:|-------------------------------------------------:|---------------------------------------------------:|--------------------------------------------------------:|------------------------------------------------:|------------------------------------------:|------------------:|-----------------:|------------------:|
|                                                3 |                                               24 |                                                120 |                                                       9 |                                              10 |                                       0.1 |         -0.133303 |        0.0157685 |                 1 |
|                                                9 |                                               12 |                                                120 |                                                      10 |                                               6 |                                       0.1 |         -0.134829 |        0.0159539 |                 2 |
|                                                9 |                                               12 |                                                120 |                                                      15 |                                              16 |                                       0.1 |         -0.135949 |        0.0143613 |                 3 |
|                                                9 |                                               24 |                                                 60 |                                                       9 |                                              16 |                                       0.1 |         -0.136359 |        0.0140694 |                 4 |
|                                               27 |                                                6 |                                                180 |                                                       9 |                                               6 |                                       0.1 |         -0.136438 |        0.014196  |                 5 |
|                                                3 |                                               24 |                                                180 |                                                      15 |                                              16 |                                       0.1 |         -0.13647  |        0.0171105 |                 6 |
|                                                3 |                                               24 |                                                 60 |                                                      10 |                                              10 |                                       0.1 |         -0.137063 |        0.0125536 |                 7 |
|                                               27 |                                                6 |                                                120 |                                                      10 |                                              16 |                                       0.1 |         -0.13725  |        0.0132018 |                 8 |
|                                                3 |                                               12 |                                                180 |                                                      10 |                                              10 |                                       0.1 |         -0.137667 |        0.0164295 |                 9 |
|                                                3 |                                                6 |                                                120 |                                                      10 |                                               6 |                                       0.1 |         -0.137763 |        0.0142687 |                10 |
|                                                3 |                                               12 |                                                120 |                                                      15 |                                               6 |                                       0.1 |         -0.138245 |        0.0157396 |                11 |
|                                               27 |                                               12 |                                                120 |                                                      10 |                                               6 |                                       0.3 |         -0.139601 |        0.0137322 |                12 |
|                                               27 |                                                6 |                                                180 |                                                      15 |                                               6 |                                       0.3 |         -0.139759 |        0.0167189 |                13 |
|                                               27 |                                                6 |                                                180 |                                                       9 |                                               6 |                                       0.3 |         -0.139823 |        0.0159466 |                14 |
|                                                9 |                                                6 |                                                180 |                                                       9 |                                              10 |                                       0.3 |         -0.142245 |        0.0164403 |                15 |


очень неплохие результаты
eta	=0.1
n_estimators=120,180,>
reg_lambda=9,3
max_depth=[6, 9],

остальное надо исследовать
```json
    "search": {
        "name": "RandomizedSearchCV",
        "file_name": "CatBoostRegressor.csv",
        "random_state": 42,
        "n_iter": 60,
        "verbose": 1,
        "param_distributions": {
            "regressor__CatBoostRegressor__n_estimators": [120, 180, 220],
            "regressor__CatBoostRegressor__eta": [0.1],
            "regressor__CatBoostRegressor__max_depth": [6, 9],
            "regressor__CatBoostRegressor__num_leaves": [6, 12, 24],
            "regressor__CatBoostRegressor__reg_lambda": [3, 9],
            "regressor__CatBoostRegressor__min_child_samples": [10, 9, 5]
        }
    },
```
второй прогон не дал серьезных изменений


|   param_regressor__CatBoostRegressor__reg_lambda |   param_regressor__CatBoostRegressor__num_leaves |   param_regressor__CatBoostRegressor__n_estimators |   param_regressor__CatBoostRegressor__min_child_samples |   param_regressor__CatBoostRegressor__max_depth |   param_regressor__CatBoostRegressor__eta |   mean_test_score |   std_test_score |   rank_test_score |
|-------------------------------------------------:|-------------------------------------------------:|---------------------------------------------------:|--------------------------------------------------------:|------------------------------------------------:|------------------------------------------:|------------------:|-----------------:|------------------:|
|                                                3 |                                               24 |                                                180 |                                                       5 |                                               9 |                                       0.1 |         -0.134052 |        0.0176277 |                 1 |
|                                                3 |                                               24 |                                                220 |                                                       5 |                                               9 |                                       0.1 |         -0.134204 |        0.0177137 |                 2 |
|                                                9 |                                               12 |                                                220 |                                                      10 |                                               6 |                                       0.1 |         -0.134463 |        0.0165871 |                 3 |
|                                                3 |                                               24 |                                                220 |                                                       9 |                                               9 |                                       0.1 |         -0.13457  |        0.0170102 |                 4 |
|                                                9 |                                               12 |                                                220 |                                                       5 |                                               9 |                                       0.1 |         -0.134589 |        0.0151425 |                 5 |
|                                                9 |                                               12 |                                                220 |                                                       9 |                                               6 |                                       0.1 |         -0.134701 |        0.0160998 |                 6 |
|                                                9 |                                               12 |                                                180 |                                                       5 |                                               6 |                                       0.1 |         -0.134731 |        0.0182419 |                 7 |
|                                                9 |                                               12 |                                                180 |                                                      10 |                                               6 |                                       0.1 |         -0.1348   |        0.0167724 |                 8 |
|                                                9 |                                               24 |                                                180 |                                                      10 |                                               6 |                                       0.1 |         -0.134817 |        0.0163795 |                 9 |
|                                                9 |                                               12 |                                                120 |                                                       5 |                                               6 |                                       0.1 |         -0.134932 |        0.0166217 |                10 |
|                                                3 |                                               24 |                                                120 |                                                       9 |                                               9 |                                       0.1 |         -0.134937 |        0.0177742 |                11 |
|                                                3 |                                               24 |                                                180 |                                                       9 |                                               6 |                                       0.1 |         -0.134937 |        0.0169902 |                12 |
|                                                9 |                                               24 |                                                220 |                                                       5 |                                               9 |                                       0.1 |         -0.134948 |        0.0144919 |                13 |
|                                                3 |                                               24 |                                                120 |                                                       9 |                                               6 |                                       0.1 |         -0.135024 |        0.017227  |                14 |
|                                                3 |                                               12 |                                                180 |                                                       5 |                                               6 |                                       0.1 |         -0.135125 |        0.0163365 |                15 |


## Вывод
лучшая модель


|   param_regressor__CatBoostRegressor__reg_lambda |   param_regressor__CatBoostRegressor__num_leaves |   param_regressor__CatBoostRegressor__n_estimators |   param_regressor__CatBoostRegressor__min_child_samples |   param_regressor__CatBoostRegressor__max_depth |   param_regressor__CatBoostRegressor__eta |   mean_test_score |   std_test_score |   rank_test_score |
|-------------------------------------------------:|-------------------------------------------------:|---------------------------------------------------:|--------------------------------------------------------:|------------------------------------------------:|------------------------------------------:|------------------:|-----------------:|------------------:|
|                                                3 |                                               24 |                                                120 |                                                       9 |                                              10 |                                       0.1 |         -0.133303 |        0.0157685 |                 1 |


```json
{
    "model": {
        "name": "CatBoostRegressor",
        "parameters": {
            "random_state": 42,
            "cat_features": [
                "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
                "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
                "MasVnrType", "Foundation", "BsmtQual", "BsmtExposure",
                "BsmtFinType1", "Heating", "CentralAir",
                "Electrical", "FireplaceQu", "GarageType", "PoolQC",
                "GarageFinish", "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
            ],
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "grow_policy": "Lossguide",
            "reg_lambda": 3,
            "num_leaves": 24,
            "n_estimators": 120,
            "min_child_samples": 9,
            "eta": 0.1,
            "max_depth": 10

        }
    },
    "features_steps": [
        {
            "name": "SimpleFiller",
            "columns": [
                {"column_name":"MSZoning", "strategy":"most_frequent"},
                {"column_name":"Exterior1st", "strategy":"most_frequent"},
                {"column_name":"Exterior2nd", "strategy":"most_frequent"},
                {"column_name":"BsmtFinSF1", "strategy":"median"},
                {"column_name":"BsmtFinSF2", "strategy":"median"},
                {"column_name":"BsmtUnfSF", "strategy":"median"},
                {"column_name":"TotalBsmtSF", "strategy":"median"},
                {"column_name":"BsmtFullBath", "strategy":"median"},
                {"column_name":"BsmtHalfBath", "strategy":"median"},
                {"column_name":"KitchenQual", "strategy":"most_frequent"},
                {"column_name":"Functional", "strategy":"most_frequent"},
                {"column_name":"GarageArea", "strategy":"median"},
                {"column_name":"GarageQual", "strategy":"most_frequent"},
                {"column_name":"GarageCond", "strategy":"most_frequent"},
                {"column_name":"SaleType", "strategy":"most_frequent"},
                {"column_name":"Electrical", "strategy":"most_frequent"}
            ]
        },
        {"name": "BldgTypeTransformer"},
        {"name": "FoundationTransformer"},
        {"name": "GarageTypeTransformer"},
        {"name": "ExterCondTransformer"},
        {"name": "HeatingQCTransformer"},
        {"name": "ExterQualTransformer"},
        {"name": "KitchenQualTransformer"},
        {"name": "ElectricalTransformer"},
        {"name": "FunctionalTransformer"},
        {"name": "SaleTypeTransformer"},
        {"name": "SaleConditionTransformer"},
        {"name": "NewFieldsTransformer"},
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
                        "LotFrontage", "LotArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ]
                },
                {
                    "column_target": "LotFrontage",
                    "columns_to_matrix": [
                        "LotArea", "MasVnrArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ]
                },
                {
                    "column_target": "GarageYrBlt",
                    "columns_to_matrix": [
                        "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1",
                        "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
                        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "Fireplaces",
                        "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
                        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea",
                        "MiscVal"
                    ],
                    "round_value": 0
                }
            ]
        }


    ],
    "numeric_columns": [
        "LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "TotalBsmtSF",
        "HeatingQC", "1stFlrSF", "GrLivArea", "KitchenQual",
        "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse", "AgeFromRemodel",
        "TotalBath", "PoolArea"
    ],
    "categorical_columns": [
        "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtExposure",
        "BsmtFinType1", "Heating", "CentralAir",
        "Electrical", "FireplaceQu", "GarageType", "PoolQC",
        "GarageFinish", "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
    ],
    "cv": {
        "name": "KFold",
        "parameters": {
            "n_splits": 5,
            "random_state": 42,
            "shuffle": true
        }
    }
}
```

* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.140042 |  0.121278 |  0.160505 |  0.128389 |  0.116299 |     0.133303 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
* Kaggle 0.12822
