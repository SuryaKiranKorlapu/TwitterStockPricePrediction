"""Model training, evaluation and single-sample prediction."""
import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

MODEL_NAMES = ["SVM", "Random Forest", "Linear Regression", "Gradient Boosting"]
SENTIMENT_FEATURES = ["Positive", "Negative", "Neutral"]


def make_model(name, p, seed):
    if name == "SVM":
        return SVR(kernel=p["svm_kernel"], C=p["svm_c"])
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=p["rf_trees"], random_state=seed)
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=p["gb_estimators"], random_state=seed)
    raise ValueError(name)


def prepare_split(data, use_adj, test_size, seed):
    features = SENTIMENT_FEATURES + (["adj_price"] if use_adj else [])
    X, y = data[features].values, data[["close_price"]].values
    idx = np.arange(len(data))
    Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, idx, test_size=test_size, random_state=seed)
    sc_x, sc_y = MinMaxScaler().fit(Xtr), MinMaxScaler().fit(ytr)  # fitted on training data only
    return {"features": features, "sc_x": sc_x, "sc_y": sc_y,
            "X_train": sc_x.transform(Xtr), "X_test": sc_x.transform(Xte),
            "y_train": sc_y.transform(ytr), "y_test": sc_y.transform(yte),
            "idx_train": itr, "idx_test": ite, "seed": seed}


def _importance(model, split, name):
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
    elif name == "Linear Regression":
        imp = np.abs(model.coef_).ravel()
    else:
        imp = permutation_importance(model, split["X_test"], split["y_test"].ravel(),
                                     n_repeats=5, random_state=split["seed"]).importances_mean
    imp = np.clip(imp, 0, None)
    return imp / imp.sum() if imp.sum() > 0 else imp


def train_model(name, params, split):
    model = make_model(name, params, split["seed"])
    t0 = time.perf_counter()
    model.fit(split["X_train"], split["y_train"].ravel())
    seconds = time.perf_counter() - t0
    pred = split["sc_y"].inverse_transform(model.predict(split["X_test"]).reshape(-1, 1)).ravel()
    actual = split["sc_y"].inverse_transform(split["y_test"]).ravel()
    return {"name": name, "model": model, "actual": actual, "pred": pred,
            "idx_test": split["idx_test"], "seconds": seconds,
            "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
            "mae": float(mean_absolute_error(actual, pred)),
            "r2": float(r2_score(actual, pred)),
            "mape": float(np.mean(np.abs((actual - pred) / actual)) * 100),
            "importance": _importance(model, split, name)}


def predict_price(result, split, row):
    x = split["sc_x"].transform(np.asarray(row, dtype=float).reshape(1, -1))
    return float(split["sc_y"].inverse_transform(result["model"].predict(x).reshape(-1, 1))[0, 0])
