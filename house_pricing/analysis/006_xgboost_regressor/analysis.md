## Цель
Обучить XGBoostRegressor

## 1) Первая попытка

* Обработка даных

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
}
```

Параметры не указывал, поэтому  Kfold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|   0.15025 |  0.151321 |  0.180211 |   0.14978 |   0.13446 |     0.153204 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

Попробуем подобрать параметры, будем ориентироваться на  CatBoostRegressor

## 2)  вторая попытка

я перебирал разные параметры, но не распишу здесь в результате

```json
{
    "random_state": 42,
    "reg_alpha": 2,
    "max_depth": 8,
    "eta": 0.1,
    "n_estimators": 150,
    "reg_lambda": 40,
    "min_child_samples": 10
}
```
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.150013 |  0.136432 |  0.157139 |  0.152655 |  0.128141 |     0.144876 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```


##  Вывод

```json
{
    "model": {
        "name": "XGBRegressor",
        "parameters": {
            "random_state": 42,
            "reg_alpha": 2,
            "max_depth": 8,
            "eta": 0.1,
            "n_estimators": 150,
            "reg_lambda": 40,
            "min_child_samples": 10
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
|  0.150013 |  0.136432 |  0.157139 |  0.152655 |  0.128141 |     0.144876 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle: 0.14921