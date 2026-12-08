from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

def build_ols_model(degree: int = 1):
    """Fit OLS on linear or polynomial features."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression(),
    )

def build_ridge_model(alpha: float = 1.0):
    """Fit Ridge after imputing and scaling the geometric features."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha),
    )

def build_regularized_model(kind: str, alpha: float, n_train: int):
    """Use a penalty strength that does not change with fold size."""
    if kind == "Ridge":
        return build_ridge_model(alpha * n_train)

    estimators = {
        "Lasso": Lasso(alpha=alpha, max_iter=5000),
        "ElasticNet": ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000),
    }
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        TransformedTargetRegressor(
            regressor=estimators[kind],
            transformer=StandardScaler(),
        ),
    )