## Цель
Обучить Decision tree

## 1) Первая попытка

###  Подготовка данных

```json
{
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
            {
                "name": "FillNANTransformers",
                "columns": [
                    {
                        "columns": [
                            "MasVnrType",
                            "BsmtCond",
                            "BsmtExposure",
                            "BsmtFinType1",
                            "BsmtFinType2",
                            "FireplaceQu",
                            "GarageType",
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
            },
            { "name": "NewFieldsTransformer"}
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
}
```

настройки кросс валидации и гипперпараметров

```json
    "search": {
        "name": "RandomizedSearchCV",
        "random_state": 42,
        "n_iter": 10,
        "verbose": 1,
        "file_name": "RandomForestRegressor.csv",
        "param_distributions": [
            {
                "regressor__RandomForestRegressor__n_estimators": [6, 15, 30],
                "regressor__RandomForestRegressor__max_depth": [6, 15, 20, 30, 40],
                "regressor__RandomForestRegressor__min_samples_leaf": [7, 12, 18, 25, 30],
                "regressor__RandomForestRegressor__min_samples_split": [7, 11, 18, 25],
                "regressor__RandomForestRegressor__criterion": ["absolute_error", "poisson"],
                "regressor__RandomForestRegressor__max_leaf_nodes": [7, 15, 20, 30]
            }
        ]
    },
    "cv": {
        "name": "KFold",
        "parameters": {
            "n_splits": 5,
            "random_state": 42,
            "shuffle": true
        }
    }
```



### Результат

|   param_regressor__RandomForestRegressor__n_estimators |   param_regressor__RandomForestRegressor__min_samples_split |   param_regressor__RandomForestRegressor__min_samples_leaf |   param_regressor__RandomForestRegressor__max_leaf_nodes |   param_regressor__RandomForestRegressor__max_depth | param_regressor__RandomForestRegressor__criterion   |   mean_test_score |   std_test_score |   rank_test_score |
|-------------------------------------------------------:|------------------------------------------------------------:|-----------------------------------------------------------:|---------------------------------------------------------:|----------------------------------------------------:|:----------------------------------------------------|------------------:|-----------------:|------------------:|
|                                                      6 |                                                          18 |                                                         12 |                                                       30 |                                                  15 | poisson                                             |         -0.173627 |       0.0138219  |                 1 |
|                                                     30 |                                                          18 |                                                         12 |                                                       20 |                                                  30 | absolute_error                                      |         -0.173711 |       0.00987838 |                 2 |
|                                                     15 |                                                          25 |                                                         18 |                                                       15 |                                                   6 | poisson                                             |         -0.177776 |       0.0125223  |                 3 |
|                                                     15 |                                                          25 |                                                         25 |                                                       30 |                                                  15 | absolute_error                                      |         -0.178383 |       0.0104461  |                 4 |
|                                                      6 |                                                          11 |                                                         12 |                                                       20 |                                                  40 | absolute_error                                      |         -0.18133  |       0.0117962  |                 5 |
|                                                     30 |                                                           7 |                                                         30 |                                                       20 |                                                  40 | absolute_error                                      |         -0.181499 |       0.00877153 |                 6 |
|                                                      6 |                                                          18 |                                                         18 |                                                       15 |                                                  15 | absolute_error                                      |         -0.18874  |       0.0112625  |                 7 |
|                                                     30 |                                                           7 |                                                         25 |                                                        7 |                                                   6 | poisson                                             |         -0.20124  |       0.0115649  |                 8 |
|                                                      6 |                                                          18 |                                                         25 |                                                        7 |                                                  15 | poisson                                             |         -0.207955 |       0.0117741  |                 9 |
|                                                      6 |                                                          25 |                                                          7 |                                                        7 |                                                  40 | poisson                                             |         -0.207974 |       0.013053   |                10 |

попробуем уменьшить глубину деревьев, чтобы лес имел разные деревья

## 2) Вторая попытка

Обработка данных

```json
{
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
        {
            "name": "FillNANTransformers",
            "columns": [
                {
                    "columns": [
                        "MasVnrType",
                        "BsmtCond",
                        "BsmtExposure",
                        "BsmtFinType1",
                        "BsmtFinType2",
                        "FireplaceQu",
                        "GarageType",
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
        },
        { "name": "NewFieldsTransformer"}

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
}
```
Подбор гипперпараметров
```json
{
    "search": {
        "name": "GridSearchCV",
        "random_state": 42,
        "verbose": 1,
        "file_name": "RandomForestRegressor.csv",
        "params_grid": [
            {
                "regressor__RandomForestRegressor__n_estimators": [150, 180, 220],
                "regressor__RandomForestRegressor__max_depth": [6, 15, 10],
                "regressor__RandomForestRegressor__min_samples_leaf": [20, 10],
                "regressor__RandomForestRegressor__min_samples_split": [11, 18],
                "regressor__RandomForestRegressor__max_leaf_nodes": [30, 20]
            }
        ]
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

|   param_regressor__RandomForestRegressor__max_depth |   param_regressor__RandomForestRegressor__max_leaf_nodes |   param_regressor__RandomForestRegressor__min_samples_leaf |   param_regressor__RandomForestRegressor__min_samples_split |   param_regressor__RandomForestRegressor__n_estimators |   mean_test_score |   std_test_score |   rank_test_score |
|----------------------------------------------------:|---------------------------------------------------------:|-----------------------------------------------------------:|------------------------------------------------------------:|-------------------------------------------------------:|------------------:|-----------------:|------------------:|
|                                                  15 |                                                       30 |                                                         10 |                                                          11 |                                                    150 |         -0.160383 |        0.0138917 |                 1 |
|                                                  10 |                                                       30 |                                                         10 |                                                          18 |                                                    150 |         -0.160383 |        0.0138917 |                 1 |
|                                                  10 |                                                       30 |                                                         10 |                                                          11 |                                                    150 |         -0.160383 |        0.0138917 |                 1 |
|                                                  15 |                                                       30 |                                                         10 |                                                          18 |                                                    150 |         -0.160383 |        0.0138917 |                 1 |
|                                                  15 |                                                       30 |                                                         10 |                                                          18 |                                                    180 |         -0.160404 |        0.0141278 |                 5 |
|                                                  15 |                                                       30 |                                                         10 |                                                          11 |                                                    180 |         -0.160404 |        0.0141278 |                 5 |
|                                                  10 |                                                       30 |                                                         10 |                                                          18 |                                                    180 |         -0.160404 |        0.0141278 |                 5 |
|                                                  10 |                                                       30 |                                                         10 |                                                          11 |                                                    180 |         -0.160404 |        0.0141278 |                 5 |
|                                                  15 |                                                       30 |                                                         10 |                                                          18 |                                                    220 |         -0.160434 |        0.014381  |                 9 |
|                                                  15 |                                                       30 |                                                         10 |                                                          11 |                                                    220 |         -0.160434 |        0.014381  |                 9 |
|                                                  10 |                                                       30 |                                                         10 |                                                          18 |                                                    220 |         -0.160434 |        0.014381  |                 9 |
|                                                  10 |                                                       30 |                                                         10 |                                                          11 |                                                    220 |         -0.160434 |        0.014381  |                 9 |
|                                                   6 |                                                       30 |                                                         10 |                                                          11 |                                                    150 |         -0.160559 |        0.0138338 |                13 |
|                                                   6 |                                                       30 |                                                         10 |                                                          18 |                                                    150 |         -0.160559 |        0.0138338 |                13 |
|                                                   6 |                                                       30 |                                                         10 |                                                          18 |                                                    180 |         -0.160622 |        0.0140076 |                15 |


## Вывод
Возьмем
|   param_regressor__RandomForestRegressor__max_depth |   param_regressor__RandomForestRegressor__max_leaf_nodes |   param_regressor__RandomForestRegressor__min_samples_leaf |   param_regressor__RandomForestRegressor__min_samples_split |   param_regressor__RandomForestRegressor__n_estimators |   mean_test_score |   std_test_score |   rank_test_score |
|----------------------------------------------------:|---------------------------------------------------------:|-----------------------------------------------------------:|------------------------------------------------------------:|-------------------------------------------------------:|------------------:|-----------------:|------------------:|
|                                                  15 |                                                       30 |                                                         10 |                                                          11 |                                                    150 |         -0.160383 |        0.0138917 |                 1 |


```json
{
    "model": {
        "name": "RandomForestRegressor",
        "parameters": {
            "random_state": 42,
            "criterion": "poisson",
            "max_depth": 15,
            "n_estimators": 150,
            "max_leaf_nodes": 30,
            "min_samples_split": 11,
            "min_samples_leaf": 10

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
        {
            "name": "FillNANTransformers",
            "columns": [
                {
                    "columns": [
                        "MasVnrType",
                        "BsmtCond",
                        "BsmtExposure",
                        "BsmtFinType1",
                        "BsmtFinType2",
                        "FireplaceQu",
                        "GarageType",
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
        },
        { "name": "NewFieldsTransformer"}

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
|  0.165846 |  0.144181 |  0.180642 |  0.166033 |  0.145211 |     0.160383 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.16370