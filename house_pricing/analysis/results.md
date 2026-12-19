# EDA

Анализ данных находится здесь. [ссылка на EDA](../train.ipynb)

# Дополнительная информация

в [examples_config](../pipeline/examples_config/) находятся примеры  конфигов разных моделей, которые вы можете передать пайплайну

в [analysis]()

# Результаты моделей

```
| model                 |   kaggle_score |   MeanKFold |
|:----------------------|---------------:|------------:|
| StackingRegressor     |        0.12539 |    0.138954 |
| CatBoostRegressor     |        0.12822 |    0.133303 |
| DNN                   |        0.136   |    0.139578 |
| LinearRegression      |        0.1427  |    0.153701 |
| XGBRegressor          |        0.14921 |    0.144876 |
| RandomForestRegressor |        0.1637  |    0.160383 |
| KNN                   |        0.16395 |    0.159201 |
| DecisionTreeRegressor |        0.19488 |    0.196852 |
```