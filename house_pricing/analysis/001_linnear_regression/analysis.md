##  Цель
    Получить первую логистическую модель

## Первая попытка

### Условия
1) Подготовка данных:
    * Снизу код который занимается преобразование
```python

    numeric_columns = ['LotFrontage', 'LotArea', 'OverallQual', 'OverallCond',
        'YearRemodAdd', 'MasVnrArea', 'ExterQual', 'ExterCond',
        'BsmtFinSF1', 'BsmtUnfSF', 'HeatingQC', '1stFlrSF', 'GrLivArea',
        'KitchenQual', 'TotRmsAbvGrd', 'Fireplaces', 'GarageArea',
        'WoodDeckSF', 'OpenPorchSF', 'AgeHouse',
    'AgeFromRemodel', 'TotalBath']

    categorical_columns = ['MSZoning', 'LotShape', 'LandContour', 'LotConfig', 'LandSlope',
        'BldgType', 'HouseStyle', 'RoofStyle',
        'MasVnrType', 'Foundation', 'BsmtQual',
        'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'Heating',
        'CentralAir', 'Electrical', 'Functional', 'FireplaceQu',
        'GarageType', 'GarageFinish', 'SaleType', 'SaleCondition',
    'MSSubClass', 'HaveGarage', 'HaveBasement']

    preprocess = ColumnTransformer(
        [
            ("StandardScaler", StandardScaler(), numeric_columns),
            ("OneHotEncoder", OneHotEncoder(handle_unknown="ignore"), categorical_columns),

        ]
    )

    # Все основные шаги в  pipeline перед обучением модели
    ('BldgTypeTransformer', transformers.BldgTypeTransformer),
    ('MSZoningSimpleFiller', transformers.MSZoningSimpleFiller),
    ('BsmtFinSF1SimpleFiller', transformers.BsmtFinSF1SimpleFiller),
    ('BsmtUnfSFSimpleFIller', transformers.BsmtUnfSFSimpleFIller),
    ('FoundationTransformer', transformers.FoundationTransformer),
    ('GarageAreaSimpleFiller', transformers.GarageAreaSimpleFiller),
    ('GarageTypeTransformer', transformers.GarageTypeTransformer),
    ('ExterCondTransformer', transformers.ExterCondTransformer),
    ('HeatingQCTransformer', transformers.HeatingQCTransformer),
    ('ExterQualTransformer', transformers.ExterQualTransformer),
    ('KitchenQualSimpleFiller', transformers.KitchenQualSimpleFiller),
    ('KitchenQualTransformer', transformers.KitchenQualTransformer),
    ('ElectricalSimpleFiller', transformers.ElectricalSimpleFiller),
    ('ElectricalTransformer', transformers.ElectricalTransformer),
    ('FunctionalSimpleFiller', transformers.FunctionalSimpleFiller),
    ('FunctionalTransformer', transformers.FunctionalTransformer),
    ('SaleTypeSimpleFiller', transformers.SaleTypeSimpleFiller),
    ('SaleTypeTransformer', transformers.SaleTypeTransformer),
    ('SaleConditionTransformer', transformers.SaleConditionTransformer),
    ('FillNANTransformers', transformers.FillNANTransformers),
    ('MasVnrAreaKNNFiller', transformers.MasVnrAreaKNNFiller),
    ('LotFrontageKNNFillerTransformer', transformers.LotFrontageKNNFillerTransformer),
    ('NewFieldsTransformer', transformers.NewFieldsTransformer),
    ('CleanLinnearTransformer', transformers.CleanLinnearTransformer),
    ('StandartScalerAndOneHotEncoder', clone(preprocess)),
```

2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Параметры обучения:
* Пока отсутствует

### Результат
    * на  kaggle получил 0.25551. Результат оказался странным, оказалось я не трансформировал результат с помощью np.log.
     В итоге после добавления и повтороного запуска той же модели, но с преобразование таргета для лосса результат оказался 0.14274
## Вывод
* Текущий  Baseline на  kaggle 0.14274. MeanKFold = 53539