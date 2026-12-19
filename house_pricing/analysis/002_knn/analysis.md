### Цель
    Испробовать KNN


## 1) Первая попытка

### Условия
1) Подготовка данных:
    * Снизу настройки предобработка
```json
{
    "features_steps": [
        {
            "name": "SimpleFiller",
            "columns": [
                {"column_name":"Electrical", "strategy":"most_frequent"},
                {"column_name":"MSZoning", "strategy":"most_frequent"},
                {"column_name":"BsmtFinSF1", "strategy":"median"},
                {"column_name":"BsmtUnfSF", "strategy":"median"},
                {"column_name":"KitchenQual", "strategy":"most_frequent"},
                {"column_name":"Functional", "strategy":"most_frequent"},
                {"column_name":"GarageArea", "strategy":"median"},
                {"column_name":"SaleType", "strategy":"most_frequent"}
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
                    "columns": ["GrLivArea","GarageArea","GarageCars","TotalBsmtSF","1stFlrSF","BsmtFinSF1","Fireplaces"],
                    "n_neighbors": 5
                },
                {
                    "column_target": "LotFrontage",
                    "columns": ["1stFlrSF","LotArea", "GrLivArea", "TotalBsmtSF", "Fireplaces", "GarageArea", "GarageCars"],
                    "n_neighbors": 5
                }
            ]
        },
        { "name": "NewFieldsTransformer"}

    ],
    "numeric_columns" :["LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "HeatingQC", "1stFlrSF", "GrLivArea",
        "KitchenQual", "TotRmsAbvGrd", "Fireplaces", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse",
    "AgeFromRemodel", "TotalBath"],
    "categorical_columns" : ["MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle",
        "MasVnrType", "Foundation", "BsmtQual",
        "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "Heating",
        "CentralAir", "Electrical", "Functional", "FireplaceQu",
        "GarageType", "GarageFinish", "SaleType", "SaleCondition",
    "MSSubClass", "HaveGarage", "HaveBasement"],
}
```

2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)
### Гиперпараметры

```python
    params_grid = [
        {
            "regressor__KNN__n_neighbors": [5, 7, 10, 12],
            "regressor__PCA__n_components": [12, 20, 25]
        }
    ]
```
### Результат
Отобразим первые пять лучших моделей. На данный момент лучший результат имеет 12 соседей и компонент

|   Количество соседей |   Количество компонент |   Средний результат |   Средний разброс по сплиту |   Место |
|---------------------:|-----------------------:|--------------------:|----------------------------:|--------:|
|                   12 |                     12 |           -0.161451 |                   0.0128998 |       1 |
|                    7 |                     12 |           -0.161535 |                   0.0150349 |       2 |
|                   10 |                     12 |           -0.161917 |                   0.0135742 |       3 |
|                    7 |                     20 |           -0.162136 |                   0.0144652 |       4 |
|                    7 |                     25 |           -0.162773 |                   0.0137208 |       5 |


Я бы попробовал  количество компонент и соседей в районе 12

## 2) Вторая попытка

###  Условия
1) Подготовка данных: такая же предобработка, как и в первой попытке
2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Гиперпараметры

```json
         "params_grid" :[
             {
                 "regressor__KNN__n_neighbors": [10, 11, 12, 13, 14],
                 "regressor__PCA__n_components": [10, 11, 12, 13, 14]
             }
         ]
```

### Результат
Отобразим первые лучшие пять моделей

|   Количество соседей |   Количество компонент |   Средний результат |   Средний разброс по сплиту |   Место |
|---------------------:|-----------------------:|--------------------:|----------------------------:|--------:|
|                   11 |                     10 |           -0.159712 |                   0.0140564 |       1 |
|                   12 |                     10 |           -0.160036 |                   0.0133632 |       2 |
|                   13 |                     10 |           -0.16008  |                   0.0122694 |       3 |
|                   10 |                     10 |           -0.160142 |                   0.0144058 |       4 |
|                   10 |                     11 |           -0.1605   |                   0.0144997 |       5 |


## Вывод
* Лучший результат показала KNN с  n_components=10, n_neighbors=11. Результат: 0.159712

* config
```json
{
    "model": {
        "name": "KNN",
        "parameters": {
            "n_neighbors": 11
        },
        "pca": {
            "random_state": 42,
            "n_components": 10
        }
    },
    "features_steps": [
        {
            "name": "SimpleFiller",
            "columns": [
                {"column_name":"Electrical", "strategy":"most_frequent"},
                {"column_name":"MSZoning", "strategy":"most_frequent"},
                {"column_name":"BsmtFinSF1", "strategy":"median"},
                {"column_name":"BsmtUnfSF", "strategy":"median"},
                {"column_name":"KitchenQual", "strategy":"most_frequent"},
                {"column_name":"Functional", "strategy":"most_frequent"},
                {"column_name":"GarageArea", "strategy":"median"},
                {"column_name":"SaleType", "strategy":"most_frequent"}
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
                    "columns_to_matrix": ["GrLivArea","GarageArea","GarageCars","TotalBsmtSF","1stFlrSF","BsmtFinSF1","Fireplaces"],
                    "n_neighbors": 5
                },
                {
                    "column_target": "LotFrontage",
                    "columns_to_matrix": ["1stFlrSF","LotArea", "GrLivArea", "TotalBsmtSF", "Fireplaces", "GarageArea", "GarageCars"],
                    "n_neighbors": 5
                }
            ]
        },
        { "name": "NewFieldsTransformer"}

    ],
    "numeric_columns" :["LotFrontage", "LotArea", "OverallQual", "OverallCond",
        "YearRemodAdd", "MasVnrArea", "ExterQual", "ExterCond",
        "BsmtFinSF1", "BsmtUnfSF", "HeatingQC", "1stFlrSF", "GrLivArea",
        "KitchenQual", "TotRmsAbvGrd", "Fireplaces", "GarageArea",
        "WoodDeckSF", "OpenPorchSF", "AgeHouse",
    "AgeFromRemodel", "TotalBath"],
    "categorical_columns" : ["MSZoning", "LotShape", "LandContour", "LotConfig", "LandSlope",
        "BldgType", "HouseStyle", "RoofStyle",
        "MasVnrType", "Foundation", "BsmtQual",
        "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "Heating",
        "CentralAir", "Electrical", "Functional", "FireplaceQu",
        "GarageType", "GarageFinish", "SaleType", "SaleCondition",
    "MSSubClass", "HaveGarage", "HaveBasement"],
    "cv": {
        "name": "StratifiedKFold",
        "parameters": {
            "n_splits": 5,
            "random_state": 42,
            "shuffle": true
        }
    }
}
```

На Kfold  результат:

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.176891 |  0.175656 |  0.147176 |  0.143521 |  0.155318 |     0.159712 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

Kaggle: 0.16395