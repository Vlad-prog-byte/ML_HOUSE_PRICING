from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_stacking_regressor(parameters, models):
    return StackingRegressor(
        estimators=models,
        cv=3,
        final_estimator=Pipeline([
            ('scaler', StandardScaler()),
            ('ridge', Ridge(**parameters))
        ])
    )