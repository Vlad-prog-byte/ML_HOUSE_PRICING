## Цель
Обучить Decision tree

## 1) Первая попытка

###  Подготовка данных

```json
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
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "HeatingQC", "1stFlrSF", "GrLivArea", "KitchenQual",
        "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse", "AgeFromRemodel",
        "TotalBath"
    ],
    "categorical_columns": [
        "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtCond", "BsmtExposure",
        "BsmtFinType1", "BsmtFinType2", "Heating", "CentralAir",
        "Electrical", "Functional", "FireplaceQu", "GarageType",
        "GarageFinish", "GarageQual", "GarageCond", "PoolQC", "Fence",
        "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
    ],
```

параметры для обучения
```json
    {
        "name": "RandomizedSearchCV",
        "random_state": 42,
        "n_iter": 60,
        "verbose": 1,
        "file_name": "DecisionTreeRegressor.csv",
        "param_distributions": [
            {
                "regressor__DecisionTreeRegressor__max_depth": [1, 5, 10, 15, 20, 30],
                "regressor__DecisionTreeRegressor__min_samples_leaf": [1, 3, 6, 12, 18],
                "regressor__DecisionTreeRegressor__min_samples_split": [2, 7, 11, 15, 18],
                "regressor__DecisionTreeRegressor__splitter": ["best", "random"],
                "regressor__DecisionTreeRegressor__criterion": ["squared_error", "absolute_error", "poisson"],
                "regressor__DecisionTreeRegressor__max_leaf_nodes": [null, 4, 10, 15, 20]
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
| param_regressor__DecisionTreeRegressor__splitter   |   param_regressor__DecisionTreeRegressor__min_samples_split |   param_regressor__DecisionTreeRegressor__min_samples_leaf |   param_regressor__DecisionTreeRegressor__max_leaf_nodes |   param_regressor__DecisionTreeRegressor__max_depth | param_regressor__DecisionTreeRegressor__criterion   |   mean_test_score |   std_test_score |   rank_test_score |
|:---------------------------------------------------|------------------------------------------------------------:|-----------------------------------------------------------:|---------------------------------------------------------:|----------------------------------------------------:|:----------------------------------------------------|------------------:|-----------------:|------------------:|
| best                                               |                                                           2 |                                                          6 |                                                      nan |                                                  20 | poisson                                             |         -0.193322 |       0.00907132 |                 1 |
| best                                               |                                                           2 |                                                          6 |                                                      nan |                                                  30 | poisson                                             |         -0.193322 |       0.00907132 |                 1 |
| random                                             |                                                          18 |                                                         18 |                                                      nan |                                                  20 | poisson                                             |         -0.195418 |       0.00761203 |                 3 |
| random                                             |                                                           7 |                                                         18 |                                                      nan |                                                  10 | poisson                                             |         -0.196884 |       0.00680089 |                 4 |
| random                                             |                                                           7 |                                                         18 |                                                      nan |                                                  20 | absolute_error                                      |         -0.19821  |       0.0142409  |                 5 |
| best                                               |                                                           7 |                                                          1 |                                                      nan |                                                   5 | squared_error                                       |         -0.200143 |       0.00741103 |                 6 |
| best                                               |                                                           2 |                                                          1 |                                                      nan |                                                   5 | poisson                                             |         -0.201071 |       0.00721902 |                 7 |
| best                                               |                                                           7 |                                                         18 |                                                       20 |                                                  30 | absolute_error                                      |         -0.202671 |       0.012977   |                 8 |
| best                                               |                                                           7 |                                                         12 |                                                       20 |                                                  30 | squared_error                                       |         -0.202882 |       0.00937222 |                 9 |
| best                                               |                                                           7 |                                                         12 |                                                       20 |                                                  20 | absolute_error                                      |         -0.202915 |       0.0128978  |                10 |

* max depth будем искать у 20, 30
* criterion: absolute_error, poisson
* max_leaf_nodes: чем больше тем лучше, попробуем опять увеличить
* min_samples_leaf  пока не  могу ничего сказать
* min_samples_split: 2 очень маленькое число, попробуем увеличить
* splitter: random

## 2) Попытка два

Предобработка данных такая же

* Поиск наилучших гипперпараметров
```json
    "search": {
        "name": "RandomizedSearchCV",
        "random_state": 42,
        "n_iter": 60,
        "verbose": 1,
        "file_name": "DecisionTreeRegressor.csv",
        "param_distributions": [
            {
                "regressor__DecisionTreeRegressor__max_depth": [15, 20, 30, 25, 40],
                "regressor__DecisionTreeRegressor__min_samples_leaf": [7, 12, 18, 25, 30],
                "regressor__DecisionTreeRegressor__min_samples_split": [7, 11, 18, 25],
                "regressor__DecisionTreeRegressor__splitter": ["random"],
                "regressor__DecisionTreeRegressor__criterion": ["absolute_error", "poisson"],
                "regressor__DecisionTreeRegressor__max_leaf_nodes": [null, 7, 15, 20, 30]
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


| param_regressor__DecisionTreeRegressor__splitter   |   param_regressor__DecisionTreeRegressor__min_samples_split |   param_regressor__DecisionTreeRegressor__min_samples_leaf |   param_regressor__DecisionTreeRegressor__max_leaf_nodes |   param_regressor__DecisionTreeRegressor__max_depth | param_regressor__DecisionTreeRegressor__criterion   |   mean_test_score |   std_test_score |   rank_test_score |
|:---------------------------------------------------|------------------------------------------------------------:|-----------------------------------------------------------:|---------------------------------------------------------:|----------------------------------------------------:|:----------------------------------------------------|------------------:|-----------------:|------------------:|
| random                                             |                                                          18 |                                                          7 |                                                      nan |                                                  40 | poisson                                             |         -0.19489  |       0.0110396  |                 1 |
| random                                             |                                                          25 |                                                         18 |                                                      nan |                                                  25 | poisson                                             |         -0.195418 |       0.00761203 |                 2 |
| random                                             |                                                          18 |                                                         18 |                                                      nan |                                                  30 | absolute_error                                      |         -0.19821  |       0.0142409  |                 3 |
| random                                             |                                                          25 |                                                         18 |                                                      nan |                                                  40 | absolute_error                                      |         -0.19821  |       0.0142409  |                 3 |
| random                                             |                                                          18 |                                                         18 |                                                      nan |                                                  15 | absolute_error                                      |         -0.19821  |       0.0142409  |                 3 |
| random                                             |                                                          25 |                                                         12 |                                                       30 |                                                  20 | poisson                                             |         -0.199889 |       0.00901689 |                 6 |
| random                                             |                                                          18 |                                                         12 |                                                       30 |                                                  40 | poisson                                             |         -0.201214 |       0.0105024  |                 7 |
| random                                             |                                                           7 |                                                         12 |                                                       30 |                                                  15 | poisson                                             |         -0.201214 |       0.0105024  |                 7 |
| random                                             |                                                          11 |                                                          7 |                                                      nan |                                                  20 | absolute_error                                      |         -0.20159  |       0.010979   |                 9 |
| random                                             |                                                          25 |                                                          7 |                                                       30 |                                                  25 | poisson                                             |         -0.201729 |       0.0101519  |                10 |


## 3) Попытка три

### Предобработка данных
Попробуем удалить некоторые колонки перед обучением модели: 

BsmtFinSF2
LowQualFinSF
GarageCars
EnclosedPorch
3SsnPorch
ScreenPorch
MiscVal
GarageQual
GarageCond
PoolQC
Fence
Street
Alley
Utilities
Condition2
RoofMatl
BsmtCond
PavedDrive
MiscFeature
MoSold
BsmtFinType2
Functional

Вернем:
PoolArea
PoolQC

features_step оставим такой же, как в предыдущих попытках, поменяем только  numeric_columns и  categorical_columns
```json
    "numeric_columns": [
        "LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "TotalBsmtSF",
        "HeatingQC", "1stFlrSF", "GrLivArea", "KitchenQual",
        "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse", "AgeFromRemodel",
        "TotalBath"
    ],
    "categorical_columns": [
        "MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
        "MasVnrType", "Foundation", "BsmtQual", "BsmtExposure",
        "BsmtFinType1", "BsmtFinType2", "Heating", "CentralAir",
        "Electrical", "Functional", "FireplaceQu", "GarageType",
        "GarageFinish", "SaleType", "SaleCondition", "MSSubClass", "HaveGarage", "HaveBasement"
    ],
```

подбор гипперпараметров возьмем из второй попытки

| param_regressor__DecisionTreeRegressor__splitter   |   param_regressor__DecisionTreeRegressor__min_samples_split |   param_regressor__DecisionTreeRegressor__min_samples_leaf |   param_regressor__DecisionTreeRegressor__max_leaf_nodes |   param_regressor__DecisionTreeRegressor__max_depth | param_regressor__DecisionTreeRegressor__criterion   |   mean_test_score |   std_test_score |   rank_test_score |
|:---------------------------------------------------|------------------------------------------------------------:|-----------------------------------------------------------:|---------------------------------------------------------:|----------------------------------------------------:|:----------------------------------------------------|------------------:|-----------------:|------------------:|
| random                                             |                                                          18 |                                                          7 |                                                      nan |                                                  40 | poisson                                             |         -0.186398 |       0.0113808  |                 1 |
| random                                             |                                                          11 |                                                          7 |                                                      nan |                                                  20 | absolute_error                                      |         -0.194307 |       0.00866401 |                 2 |
| random                                             |                                                          11 |                                                          7 |                                                      nan |                                                  20 | poisson                                             |         -0.194665 |       0.0104445  |                 3 |
| random                                             |                                                          11 |                                                          7 |                                                      nan |                                                  40 | poisson                                             |         -0.194665 |       0.0104445  |                 3 |
| random                                             |                                                          18 |                                                         12 |                                                       30 |                                                  40 | poisson                                             |         -0.201107 |       0.00839033 |                 5 |
| random                                             |                                                           7 |                                                         12 |                                                       30 |                                                  15 | poisson                                             |         -0.201107 |       0.00839033 |                 5 |
| random                                             |                                                          25 |                                                         12 |                                                       30 |                                                  20 | poisson                                             |         -0.201202 |       0.0083746  |                 7 |
| random                                             |                                                           7 |                                                          7 |                                                       30 |                                                  30 | absolute_error                                      |         -0.202114 |       0.00398707 |                 8 |
| random                                             |                                                          25 |                                                         18 |                                                      nan |                                                  40 | absolute_error                                      |         -0.202719 |       0.00590921 |                 9 |
| random                                             |                                                          18 |                                                         18 |                                                      nan |                                                  30 | absolute_error                                      |         -0.202719 |       0.00590921 |                 9 |


## Вывод
Лучшей моделью оказалась

| param_regressor__DecisionTreeRegressor__splitter   |   param_regressor__DecisionTreeRegressor__min_samples_split |   param_regressor__DecisionTreeRegressor__min_samples_leaf |   param_regressor__DecisionTreeRegressor__max_leaf_nodes |   param_regressor__DecisionTreeRegressor__max_depth | param_regressor__DecisionTreeRegressor__criterion   |   mean_test_score |   std_test_score |   rank_test_score |
|:---------------------------------------------------|------------------------------------------------------------:|-----------------------------------------------------------:|---------------------------------------------------------:|----------------------------------------------------:|:----------------------------------------------------|------------------:|-----------------:|------------------:|
| random                                             |                                                          18 |                                                          7 |                                                      nan |                                                  40 | poisson                                             |         -0.186398 |       0.0113808  |                 1 |


```json
    {
    "model": {
        "name": "DecisionTreeRegressor",
        "parameters": {
            "random_state": 42,
            "splitter": "random",
            "min_samples_split": 18,
            "min_samples_leaf": 7,
            "max_leaf_nodes": null,
            "max_depth": 40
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

* KFold:

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|   0.18752 |  0.202518 |  0.204856 |  0.207639 |  0.181727 |     0.196852 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle: 0.19488