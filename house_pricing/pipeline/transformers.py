import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.impute import SimpleImputer
from typing import Any
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA

from ML_HW_2.house_pricing.pipeline.config import FeatureStep

# BldgType: объединить 2fmCon и  Duplex
def preprocess_BldgType(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.BldgType = data.BldgType.replace(to_replace='2fmCon', value='Duplex')
    return data
BldgTypeTransformer = FunctionTransformer(preprocess_BldgType)

# Foundation - я бы объединил, возможно, wood, slab,stone -> others
def preprocess_Foundation(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.Foundation = data.Foundation.map({
        'PConc': 'PConc',
        'CBlock': 'CBlock',
        'BrkTil': 'BrkTil',
        'Slab': 'Others',
        'Stone': 'Others',
        'Wood': 'Others'
    })
    return data
FoundationTransformer = FunctionTransformer(preprocess_Foundation)

'''
GarageType - изучил информацию в интернете по типам данных гаражов,
считаю, что можно объединить Attchd и  BuiltIn.
Еще я бы объединил CarPort Basment 2Types в один параметр и назвал бы  Others.
Тогда останется  AttchdAndBuitIn, NAN, Detchd и others
'''
def preprocess_GarageType(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.GarageType = data.GarageType.map({
        'Attchd': 'Attchd',
        'BuiltIn': 'Attchd',
        'Detchd': 'Detchd',
        'CarPort': 'Others',
        'Basment': 'Others',
        '2Types': 'Others'
    })
    return data
GarageTypeTransformer = FunctionTransformer(preprocess_GarageType)

# preprocess any quality by quality map
def preprocess_quality(data: pd.DataFrame, column_name: str, quality_map: dict[str, Any]):
    data = data.copy()
    data[column_name] = data[column_name].map(quality_map)
    return data

common_quality_map = {
    'Ex': 5,
    'Gd': 4,
    'TA': 3,
    'Fa': 2,
    'Po': 1,
}
HeatingQCTransformer = FunctionTransformer(preprocess_quality, kw_args={'column_name': 'HeatingQC', 'quality_map': common_quality_map})
ExterQualTransformer = FunctionTransformer(preprocess_quality, kw_args={'column_name': 'ExterQual', 'quality_map': common_quality_map})
KitchenQualTransformer = FunctionTransformer(preprocess_quality, kw_args={'column_name': 'KitchenQual', 'quality_map': common_quality_map})
ExterCondTransformer = FunctionTransformer(preprocess_quality, kw_args={'column_name': 'ExterCond', 'quality_map': common_quality_map})

def set_up_category_type(data: pd.DataFrame, columns_name: list[str]):
    data = data.copy()
    data[columns_name].astype('category')
    return data

def CategoryTypeTransformer(columns_name: list[str]):
    return FunctionalTransformer(
        set_up_category_type,
        kw_args={'columns_name': columns_name}
    )

# preprocess Electrical.  все значения кроме  SBrkr в  others. пропуск заполнить 
def preprocess_Electrical(data: pd.DataFrame):
    data = data.copy()
    data.Electrical = data.Electrical.map({
        'SBrkr': 'SBrkr',
        'FuseA': 'Others',
        'FuseF': 'Others',
        'FuseP': 'Others',
        'Mix': 'Others',
    })
    return data
ElectricalTransformer = FunctionTransformer(preprocess_Electrical)

# change from Sev to Mod
def preprocess_Functional(data: pd.DataFrame):
    data = data.copy()
    data.Functional = data.Functional.replace(to_replace='Sev', value='Mod')
    return data
FunctionalTransformer = FunctionTransformer(preprocess_Functional)

'''
Я бы объединил все продажи по контраску ConLD, ConLI, ConLw, Con -> CON.
WD, New, COD оставил бы независимыми.
CWD  я бы объединил с  WD.
'''
def preprocess_SaleType(data: pd.DataFrame):
    data = data.copy()
    data.SaleType = data.SaleType.map({
        'WD': 'WD',
        'New': 'New',
        'COD': 'COD',
        'ConLD': 'CON',
        'ConLI': 'CON',
        'ConLw': 'CON',
        'CWD': 'WD',
        'Oth': 'Oth',
        'Con': 'CON',
    })
    return data
SaleTypeTransformer = FunctionTransformer(preprocess_SaleType)

'''
- Объединить AdjLand и Alloca, тк и там и там покупается часть земли.
В Abnorml продаем подешевле, чтобы получить быстрее деньги, а между семьями я думаю, тоже цена не будет высокой

- Объединить Family и Abnorml, тк и там и там продется дешевле.

- Объединить Alloca и AdjLand обе категории означают покупку «комплектом»
'''
def preprocess_SaleCondition(data: pd.DataFrame):
    data = data.copy()
    data.SaleCondition = data.SaleCondition.map({
        'Normal': 'Normal',
        'Partial': 'Partial',
        'Abnorml': 'Abnorml',
        'Family': 'Abnorml',
        'Alloca': 'Alloca',
        'AdjLand': 'Alloca',
    })
    return data
SaleConditionTransformer = FunctionTransformer(preprocess_SaleCondition)

def add_new_fields(data: pd.DataFrame):
    data = data.copy()
    data['AgeHouse'] = data.YrSold - data.YearBuilt
    data['AgeFromRemodel'] = data.YrSold - data.YearRemodAdd
    data['HaveGarage'] = data.GarageFinish.notna().astype(int)
    data['HaveBasement'] = data.BsmtQual.notna().astype(int)
    data['TotalBath'] = data.FullBath.fillna(0) + data.HalfBath.fillna(0) + data.BsmtHalfBath.fillna(0) + data.BsmtFullBath.fillna(0)
    return data
NewFieldsTransformer = FunctionTransformer(add_new_fields)


columns_for_nan = [
    'MasVnrType',
    'BsmtQual',
    'BsmtExposure',
    'BsmtFinType1',
    'BsmtFinType2',
    'FireplaceQu',
    'GarageType',
    'GarageFinish',
]

def preprocess_columns_for_fill_NAN(data: pd.DataFrame, columns: list[str]):
    data = data.copy()
    data[columns] = data[columns].fillna('NAN')
    return data

def FillNANTransformers(columns: list[str]):
    return FunctionTransformer(
        preprocess_columns_for_fill_NAN,
        kw_args={'columns': columns}
    )

class SimpleFiller(BaseEstimator, TransformerMixin):
    def __init__(self, column_name: str, strategy: str):
        super().__init__()
        self.column_name = column_name
        self.strategy = strategy

    def fit(self, X: pd.DataFrame, y=None):
        self.__imputer = SimpleImputer(strategy=self.strategy)
        self.__imputer.fit(X[[self.column_name]])
        return self

    def transform(self, X: pd.DataFrame, y=None):
        X = X.copy()
        X[self.column_name] = self.__imputer.transform(X[[self.column_name]]).ravel()
        return X

ElectricalSimpleFiller = SimpleFiller(column_name='Electrical', strategy='most_frequent')
MSZoningSimpleFiller = SimpleFiller(column_name='MSZoning', strategy='most_frequent')
BsmtFinSF1SimpleFiller = SimpleFiller(column_name='BsmtFinSF1', strategy='median')
BsmtUnfSFSimpleFIller = SimpleFiller(column_name='BsmtUnfSF', strategy='median')
KitchenQualSimpleFiller =  SimpleFiller(column_name='KitchenQual', strategy='most_frequent')
FunctionalSimpleFiller = SimpleFiller(column_name='Functional', strategy='most_frequent')
GarageAreaSimpleFiller = SimpleFiller(column_name='GarageArea', strategy='median')
SaleTypeSimpleFiller = SimpleFiller(column_name='SaleType', strategy='most_frequent')

class KNNFiller(BaseEstimator, TransformerMixin):
    def __get_most_corr_columns(self, X: pd.DataFrame):
        corr_matrix = X[[self.column_target, *self.columns_to_matrix]].corr()
        corr_columns = corr_matrix.loc[self.column_target].reset_index()
        corr_columns[self.column_target] = corr_columns[self.column_target].abs()#.apply(lambda a: a if a > 0 else -1 * a)
        corr_columns = corr_columns.sort_values(by=self.column_target, ascending=False)
        corr_columns = corr_columns[corr_columns['index'] != self.column_target]
        corr_columns = corr_columns.dropna(subset=[self.column_target])
        return corr_columns.head(5)['index'].to_list()

    def __init__(self, column_target: str, columns_to_matrix: list[str], n_neighbors: int = 5, round_value: int = 4):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.column_target = column_target
        self.columns_to_matrix = columns_to_matrix
        self.round_value = round_value

    def fit(self, X, y=None):
        self.pipe = make_pipeline(
            StandardScaler(),
            KNNImputer(n_neighbors=self.n_neighbors)
        )
        self.columns = self.__get_most_corr_columns(X)
        self.pipe.fit(X[[self.column_target, *self.columns]])

        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X).copy()
        X_scaled = self.pipe.transform(X[[self.column_target, *self.columns]])
        X_unscaled_ready = self.pipe.named_steps['standardscaler'].inverse_transform(X_scaled)
        df_X = pd.DataFrame(
            X_unscaled_ready,
            columns=[self.column_target, *self.columns],
            index=X.index
        )
        df_X = df_X.round({self.column_target: self.round_value})


        missing = X[self.column_target].isna()
        X.loc[missing, self.column_target] = df_X.loc[missing, self.column_target]
        return X


def create_simple_fillers(array_args: list[dict[str, Any]]):
    simple_fillers = []
    for args in array_args:
        simple_fillers.append(
            (
                f'{args["column_name"]}SimpleFiller',
                SimpleFiller(**args)
            )
        )
    return simple_fillers

def create_knn_fillers(array_args: list[dict[str, Any]]):
    knn_fillers = []
    for args in array_args:
        knn_fillers.append(
            (
                f'{args["column_target"]}KNNFiller',
                KNNFiller(**args)
            )
        )
    return knn_fillers

def get_preprocesses(model_name: str, numeric_columns: list[str], categorical_columns: list[str], feature_steps: list[FeatureStep], pca_config: dict[str, Any] | None = None):
    preprocesses = []
    for feature_step in feature_steps:
        name = feature_step['name']
        if name == 'SimpleFiller':
            preprocesses = preprocesses + create_simple_fillers(feature_step['columns'])
        if name == 'KNNFiller':
            preprocesses = preprocesses + create_knn_fillers(feature_step['columns'])
        if name == 'NewFieldsTransformer':
            preprocesses.append(('NewFieldsTransformer', NewFieldsTransformer))
        if name == 'FillNANTransformers':
            preprocesses.append(('FillNANTransformers', FillNANTransformers(**feature_step['columns'][0])))
        if name == 'BldgTypeTransformer':
            preprocesses.append(('BldgTypeTransformer', BldgTypeTransformer))
        if name == 'FoundationTransformer':
            preprocesses.append(('FoundationTransformer', FoundationTransformer))
        if name == 'GarageAreaSimpleFiller':
            preprocesses.append(('GarageAreaSimpleFiller', GarageAreaSimpleFiller))
        if name == 'GarageTypeTransformer':
            preprocesses.append(('GarageTypeTransformer', GarageTypeTransformer))
        if name == 'ExterCondTransformer':
            preprocesses.append(('ExterCondTransformer', ExterCondTransformer))
        if name == 'HeatingQCTransformer':
            preprocesses.append(('HeatingQCTransformer', HeatingQCTransformer))
        if name == 'ExterQualTransformer':
            preprocesses.append(('ExterQualTransformer', ExterQualTransformer))
        if name == 'KitchenQualTransformer':
            preprocesses.append(('KitchenQualTransformer', KitchenQualTransformer))
        if name == 'ElectricalTransformer':
            preprocesses.append(('ElectricalTransformer', ElectricalTransformer))
        if name == 'FunctionalTransformer':
            preprocesses.append(('FunctionalTransformer', FunctionalTransformer))
        if name == 'SaleTypeTransformer':
            preprocesses.append(('SaleTypeTransformer', SaleTypeTransformer))
        if name == 'SaleConditionTransformer':
            preprocesses.append(('SaleConditionTransformer', SaleConditionTransformer))

    if model_name == 'XGBoostRegressor':
        preprocesses.append(('CategoryTypeTransformer', CategoryTypeTransformer(categorical_columns)))
    if model_name not in ('CatBoostRegressor', 'XGBoostRegressor'):
        preprocess = ColumnTransformer(
            [
                ("StandardScaler", StandardScaler(), numeric_columns),
                ("OneHotEncoder", OneHotEncoder(handle_unknown="ignore"), categorical_columns),

            ],
            sparse_threshold=0.0 if model_name == "dnn" else 0.3,
        )
    else:
        preprocess = ColumnTransformer(
            [
                ("numeric", "passthrough", numeric_columns),
                ("categorical", "passthrough", categorical_columns),
            ],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

    preprocesses.append(('StandardScalerAndOneHotEncoder', preprocess))
    if pca_config is not None:
        preprocesses.append(('PCA', PCA(**pca_config)))
    return preprocesses