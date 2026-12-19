##  Цель
    Получить первую логистическую модель

## Первая попытка

### Условия
1) Подготовка данных:
    * Снизу код который занимается преобразование
```json
{
    "model": {
        "name": "LinearRegression",
        "parameters": {}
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

2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Параметры обучения:
* Пока отсутствует

### Результат
    * на  kaggle получил 0.25551. Результат оказался странным, оказалось я не трансформировал результат с помощью np.log.
     В итоге после добавления и повтороного запуска той же модели, но с преобразование таргета для лосса результат оказался 0.14274
## Вывод
* Текущий  Baseline на  kaggle 0.14270. MeanKFold =  0.153701