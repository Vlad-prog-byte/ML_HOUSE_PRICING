import pandas as pd
import numpy as np
import logging
import warnings
import argparse
import os
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import make_scorer

import transformers as transformers
from config import Config, Model, Search, CV, get_config, FeatureStep
from model import get_model
from common import read_train_test_df, write_submission, script_dir, write_history_losses
from stacking_regressor import create_stacking_regressor

logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    encoding="utf-8",
)
logging.captureWarnings(True)
warnings.simplefilter("default")



def make_k_fold(
    X: pd.DataFrame,
    y: pd.DataFrame,
    model: Pipeline,
    model_name: str,
    zoom_start: int | None = None,
    n_splits: int = 5,
    shuffle:bool = True,
    random_state: int = 42,
):
    skf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    folds_rmse = []
    if model_name == 'dnn':
        val_losses = {}
        train_losses = {}
    for i, (train_index, val_index) in enumerate(skf.split(X, y)):
        train_data, val_data = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]


        if model_name == 'dnn':
            fold_pipeline = clone(model.regressor)
            preprocessing = fold_pipeline[:-1]
            dnn = fold_pipeline.named_steps["dnn"]

            X_train = preprocessing.fit_transform(train_data)
            X_val = preprocessing.transform(val_data)

            y_train_log = np.log(y_train.to_numpy())
            y_val_log = np.log(y_val.to_numpy())


            dnn.fit(X_train, y_train_log, validation_data=(X_val, y_val_log))

            train_losses[i] = dnn.train_losses
            val_losses[i] = dnn.val_losses

            y_pred_log = dnn.predict(X_val)
            rmse = root_mean_squared_error(y_val_log, y_pred_log)
        else:
            fitted_model = model.fit(train_data, y_train)
            y_pred = fitted_model.predict(val_data)
            rmse = root_mean_squared_error(np.log(y_val), np.log(y_pred))
        print(f'{i} KFold ended.')
        folds_rmse.append(rmse)
    table_view = {}
    for i in range(len(folds_rmse)):
        table_view[f'{i} Kfold'] = folds_rmse[i]
    table_view['Mean KFold'] = np.mean(folds_rmse)
    df = pd.DataFrame([table_view])
    print(df.to_markdown(index=False, tablefmt="grid"))

    if model_name == 'dnn':
        val_losses_mean = get_mean_losses_by_fold(val_losses)
        train_losses_mean = get_mean_losses_by_fold(train_losses)
        write_history_losses(train_losses_mean, val_losses_mean, zoom_start)

def get_mean_losses_by_fold(fold_losses):
    return np.mean(np.sqrt(list(fold_losses.values())), axis=0)

def create_pipeline(model_config: Model, numeric_columns: list[str] | None, categorical_columns: list[str] | None, feature_steps: list[FeatureStep] | None) -> Pipeline:
    # ensembles
    if model_config['name'] == 'StackingRegressor':
        models = []
        inherit_models_config = model_config['models']
        for index, inherit_model_config in enumerate(inherit_models_config):
            name = inherit_model_config['model']['name'] + f'_{index}'
            pipeline = create_pipeline(
                inherit_model_config['model'],
                inherit_model_config['numeric_columns'],
                inherit_model_config['categorical_columns'],
                inherit_model_config['features_steps'],
            )
            models.append((name, pipeline))
        return create_stacking_regressor(model_config['parameters'], models)

    preprocesses = transformers.get_preprocesses(
        model_config['name'],
        numeric_columns,
        categorical_columns,
        feature_steps,
        model_config.get('pca'),
    )
    model = get_model(model_config)

    if model_config['name'] in [
        'LinearRegression',
        'Ridge',
        'Lasso',
        'ElasticNet',
        'KNN',
        'DecisionTreeRegressor',
        'RandomForestRegressor',
        'CatBoostRegressor',
        'dnn',
        'XGBRegressor',
    ]:
        pipe = Pipeline(
            steps=[
                *preprocesses,
                (model_config['name'], model)
            ]
        )
        return TransformedTargetRegressor(regressor=pipe,func=np.log, inverse_func=np.exp)

    raise Exception('Pipeline does not create')

def log_rmse(y_true, y_pred):
    return root_mean_squared_error(np.log(y_true), np.log(y_pred))

def make_search_cv(X: pd.DataFrame, y: pd.DataFrame, pipeline, search: Search, cv: CV) -> GridSearchCV | RandomizedSearchCV:
    if search['name'] == 'GridSearchCV':
        grid_search_cv = GridSearchCV(
            estimator=pipeline,
            verbose=search['verbose'],
            param_grid=search['params_grid'],
            cv=KFold(**cv['parameters']),
            scoring=make_scorer(log_rmse, greater_is_better=False),
        )
        grid_search_cv.fit(X, y)
        return grid_search_cv
    if search['name'] == 'RandomizedSearchCV':
        randomized_search_cv = RandomizedSearchCV(
            estimator=pipeline,
            random_state=search['random_state'],
            param_distributions=search['param_distributions'],
            n_iter=search['n_iter'],
            verbose=search['verbose'],
            cv=KFold(**cv['parameters']),
            error_score='raise',
             scoring=make_scorer(log_rmse, greater_is_better=False),
        )
        randomized_search_cv.fit(X, y)
        return randomized_search_cv


def train_and_validate_model(config: Config, X: pd.DataFrame, y: pd.DataFrame, pipeline: Pipeline) -> Pipeline | BaseEstimator:
    if config.get('search') is not None:
        search_cv = make_search_cv(X=X, y=y, pipeline=pipeline, search=config['search'], cv=config['cv'])
        fitted_model = search_cv.best_estimator_
        df_metric = pd.DataFrame(search_cv.cv_results_)
        columns = [column for column in df_metric.columns if column.startswith('split')] + ['mean_fit_time', 'std_fit_time', 'mean_score_time', 'std_score_time']
        df_metric = df_metric.drop(columns=columns)
        print(f"Best CV log RMSE: {-search_cv.best_score_:.5f}")
        write_submission(data=df_metric.sort_values(by='rank_test_score'), info='Search cv', file_name=config['search'].get('file_name'))
    else:
        if config.get('cv') is not None:
            make_k_fold(
                X=X,
                y=y,
                model=pipeline,
                model_name=config['model']['name'],
                **config['cv']['parameters']
            )

        fitted_model = pipeline.fit(X, y)
    return fitted_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(script_dir, 'config.json'),
        help="path to config pipeline"
    )
    args = parser.parse_args()
    config = get_config(args.config)

    # Read Data
    df_train, df_test = read_train_test_df()

    # get pipeline

    pipeline = create_pipeline(
        config['model'],
        config.get('numeric_columns'),
        config.get('categorical_columns'),
        config.get('features_steps'),
    )
    y = df_train.SalePrice
    X = df_train.drop(columns=['SalePrice'])

    #cross-validation
    fitted_model = train_and_validate_model(
        config=config,
        X=X,
        y=y,
        pipeline=pipeline
    )

    # compute answers for test data
    y_pred = fitted_model.predict(df_test)
    submission = pd.DataFrame({
        "Id": df_test["Id"].to_numpy(),
        "SalePrice": np.asarray(y_pred, dtype=int),
    })
    write_submission(data=submission, file_name='submission.csv', info='Submission')

if __name__ == "__main__":
    main()
