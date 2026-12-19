# House Prices — Advanced Regression Techniques

Проект посвящён прогнозированию стоимости недвижимости в рамках соревнования Kaggle [House Prices — Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

В репозитории собраны исследовательский анализ данных (EDA), эксперименты по подбору гиперпараметров и пайплайн для обучения и оценки моделей машинного обучения.

## Поддерживаемые модели

- LinearRegression
- Lasso
- KNN
- DecisionTreeRegressor
- RandomForestRegressor
- DNN
- CatBoostRegressor
- XGBRegressor
- StackingRegressor

## Установка

Все команды выполняйте из корневой директории репозитория.

Создайте виртуальное окружение и установите зависимости из [requirements.txt](./house_pricing/requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r house_pricing/requirements.txt
```

Эти шаги также можно выполнить с помощью скрипта [setup.sh](./setup.sh). Если окружение уже существует, скрипт только активирует его.

```bash
source setup.sh
```

## Загрузка данных

Если директория `house_pricing/pipeline/data/` отсутствует или пуста, пайплайн автоматически загружает датасет с помощью `kagglehub`. Для этого авторизуйтесь в Kaggle и примите правила соревнования.

Также можно самостоятельно поместить файлы `train.csv` и `test.csv` в эту директорию.

## Запуск пайплайна

По умолчанию пайплайн использует [config.json](./house_pricing/pipeline/config.json) с настройками StackingRegressor. Эта модель показала лучший результат на Kaggle в ходе экспериментов.

```bash
python house_pricing/pipeline/main.py
```

Чтобы запустить другую модель, передайте путь к её конфигурации через аргумент `--config`. Например, для KNN выполните команду

```bash
python house_pricing/pipeline/main.py \
    --config house_pricing/pipeline/examples_config/KNN.json
```

Примеры конфигураций находятся в директории [examples_config](./house_pricing/pipeline/examples_config/).

После обучения пайплайн сохраняет предсказания в файл `house_pricing/pipeline/result/submission.csv`.

## Исследовательский анализ данных (EDA)

Анализ данных представлен в ноутбуке [train.ipynb](./house_pricing/train.ipynb).

## Эксперименты

В директории [analysis](./house_pricing/analysis/) собраны описания подбора гиперпараметров и результаты обучения каждой модели.

- [Linear Regression](./house_pricing/analysis/001_linnear_regression/analysis.md)
- [KNN](./house_pricing/analysis/002_knn/analysis.md)
- [Decision Tree](./house_pricing/analysis/003_desicion_tree/analysis.md)
- [Random Forest](./house_pricing/analysis/004_random_forest/analysis.md)
- [CatBoost](./house_pricing/analysis/005_catboost/analysis.md)
- [XGBoost](./house_pricing/analysis/006_xgboost_regressor/analysis.md)
- [DNN](./house_pricing/analysis/007_dnn/analysis.md)
- [Stacking Regressor](./house_pricing/analysis/008_stacking_regressor/analysis.md)

## Результаты моделей

Качество моделей оценивается по RMSE между логарифмами предсказанных и фактических цен. В столбце Mean K-Fold указано среднее значение метрики по фолдам кросс-валидации. В обоих столбцах меньшее значение означает лучший результат.

| Модель | Kaggle Score | Mean K-Fold |
|:---|---:|---:|
| StackingRegressor | **0.12539** | 0.138954 |
| CatBoostRegressor | 0.12822 | **0.133303** |
| DNN | 0.13600 | 0.139578 |
| LinearRegression | 0.14270 | 0.153701 |
| XGBRegressor | 0.14921 | 0.144876 |
| RandomForestRegressor | 0.16370 | 0.160383 |
| KNN | 0.16395 | 0.159201 |
| DecisionTreeRegressor | 0.19488 | 0.196852 |

Лучший результат на Kaggle показал **StackingRegressor (0.12539)**. На кросс-валидации лучший средний результат получил **CatBoostRegressor (0.133303)**.
