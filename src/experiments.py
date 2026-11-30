"""Пять сопоставимых экспериментов: подбор на train, итоговая оценка на test."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .models import *
from .data import ROOT, load_data

TITLES = {1: "KNN", 2: "Логистическая и линейная регрессия", 3: "Решающее дерево",
          4: "Случайный лес", 5: "Градиентный бустинг"}
VARIANTS = ["sklearn_baseline", "sklearn_improved", "own_baseline", "own_improved"]


def preprocessing(task, scale=False, drop=None):
    if task == "classification":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler() if scale else "passthrough")])
    numeric = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler() if scale else "passthrough")])
    return ColumnTransformer([("numeric", num, numeric),
                              ("origin", OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False), ["origin"])])


def specification(lab, task):
    c = task == "classification"
    if lab == 1:
        lib = KNeighborsClassifier() if c else KNeighborsRegressor()
        own = OwnKNNClassifier() if c else OwnKNNRegressor()
        grid = {"model__n_neighbors": [3, 9, 17], "model__weights": ["uniform", "distance"], "model__p": [1, 2]}
        base_scale = False
    elif lab == 2:
        # Reference-category encoding below removes the dummy-variable trap;
        # SVD also avoids normal-equation conditioning issues at alpha=0.
        lib = LogisticRegression(C=1., max_iter=2000) if c else Ridge(alpha=0., solver="svd")
        own = OwnLogisticClassifier(C=1.) if c else OwnLinearRegressor(alpha=0.)
        grid = {"model__C": [.1, 1., 10.]} if c else {"poly__degree": [1, 2], "model__alpha": [.1, 1., 10.]}
        base_scale = True
    elif lab == 3:
        lib = DecisionTreeClassifier(max_depth=8, min_samples_leaf=2, random_state=42) if c else DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, random_state=42)
        own = OwnTreeClassifier() if c else OwnTreeRegressor()
        grid = {"model__max_depth": [4, 8, 12], "model__min_samples_leaf": [2, 6, 12]}
        base_scale = False
    elif lab == 4:
        args = dict(n_estimators=20, max_depth=8, min_samples_leaf=2, max_features="sqrt", random_state=42)
        lib = RandomForestClassifier(**args) if c else RandomForestRegressor(**args)
        own = OwnForestClassifier() if c else OwnForestRegressor()
        grid = {"model__n_estimators": [20, 40], "model__max_depth": [8, 12], "model__max_features": ["sqrt", 1.0]}
        base_scale = False
    else:
        args = dict(n_estimators=25, learning_rate=.1, max_depth=2, min_samples_leaf=3, random_state=42)
        lib = GradientBoostingClassifier(**args) if c else GradientBoostingRegressor(**args)
        own = OwnBoostClassifier() if c else OwnBoostRegressor()
        grid = {"model__n_estimators": [25, 60], "model__learning_rate": [.1, .3], "model__max_depth": [2, 3]}
        base_scale = False
    base = Pipeline([("pre", preprocessing(task, base_scale, drop="first" if lab == 2 else None)),
                     ("poly", "passthrough"), ("model", lib)])
    candidate = clone(base)
    if lab in (1, 2):
        # Include baseline preprocessing as a candidate, so CV can reject scaling.
        grid["pre"] = [preprocessing(task, False), preprocessing(task, True)] if lab == 1 else [preprocessing(task, True, drop="first")]
    if lab == 2 and not c:
        candidate.set_params(poly=PolynomialFeatures(include_bias=False))
    return base, candidate, own, grid


def score(task, y, pred):
    if task == "classification":
        return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred)}


def serial_params(params):
    return {key: value if isinstance(value, (int, float, str, bool, type(None))) else str(value)
            for key, value in params.items()}


def run_task(lab, task):
    data = load_data(task)
    X, y = data["X_train"], data["y_train"]
    base, candidate, own, grid = specification(lab, task)
    cv = StratifiedKFold(5, shuffle=True, random_state=42) if task == "classification" else KFold(5, shuffle=True, random_state=42)
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    # Evaluate baseline in precisely the same folds, without using the test set.
    from sklearn.model_selection import cross_val_score
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        base_scores = cross_val_score(base, X, y, cv=cv, scoring=scoring, n_jobs=1)
        search = GridSearchCV(candidate, grid, cv=cv, scoring=scoring, n_jobs=1, refit=False, error_score="raise")
        search.fit(X, y)
    search_seconds = time.perf_counter()-started
    improved = clone(candidate).set_params(**search.best_params_)
    # Retain baseline if no candidate beats it on the training folds.
    selected = search.best_score_ > base_scores.mean()+1e-12
    if not selected:
        improved = clone(base)
    own_base = clone(base).set_params(model=clone(own))
    own_improved = clone(improved).set_params(model=clone(own))
    transferred = {key.split("__", 1)[1]: value for key, value in improved.get_params().items()
                   if key.startswith("model__") and key.split("__", 1)[1] in own.get_params()}
    own_improved.set_params(**{"model__"+k: v for k, v in transferred.items()})
    rows, predictions = [], {}
    for variant, model in zip(VARIANTS, [base, improved, own_base, own_improved]):
        print(f"Lab {lab} {task}: {variant}", flush=True)
        with threadpool_limits(limits=1):
            start = time.perf_counter()
            model.fit(X, y)
            fit_time = time.perf_counter()-start
            start = time.perf_counter()
            pred = model.predict(data["X_test"])
            predict_time = time.perf_counter()-start
        predictions[variant] = pred
        rows.append({"lab": lab, "algorithm": TITLES[lab], "task": task, "variant": variant,
                     "fit_seconds": fit_time, "predict_seconds": predict_time,
                     **score(task, data["y_test"], pred)})
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(folder/f"lab{lab}_{task}.csv", index=False)
    cv_table = pd.DataFrame(search.cv_results_)
    columns = ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    cv_table[columns].to_csv(folder/f"lab{lab}_{task}_cv.csv", index=False)
    report = {"best_candidate": serial_params(search.best_params_), "candidate_cv": search.best_score_,
              "baseline_cv_mean": base_scores.mean(), "baseline_cv_std": base_scores.std(),
              "selected_candidate": bool(selected), "search_seconds": search_seconds,
              "own_parameters_transferred": serial_params(transferred),
              "audit": data["audit"], "train_indices": data["train_indices"].tolist(),
              "test_indices": data["test_indices"].tolist()}
    (folder/f"lab{lab}_{task}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"row_index": data["test_indices"], "actual": data["y_test"].to_numpy(),
                  **predictions}).to_csv(folder/f"lab{lab}_{task}_predictions.csv", index=False)
    return results, report, predictions


def conclusion(results, report):
    task = results.iloc[0]["task"]
    metric = "macro_f1" if task == "classification" else "rmse"
    values = results.set_index("variant")[metric]
    delta = values["sklearn_improved"]-values["sklearn_baseline"]
    better = delta > 1e-12 if task == "classification" else delta < -1e-12
    status = "улучшение" if better else "отсутствие улучшения"
    own_delta = values["own_improved"]-values["own_baseline"]
    return (f"На test получено **{status}** библиотечной модели: {metric} "
            f"{values['sklearn_baseline']:.4f} → {values['sklearn_improved']:.4f} (Δ={delta:+.4f}). "
            f"У собственной реализации: {values['own_baseline']:.4f} → {values['own_improved']:.4f} "
            f"(Δ={own_delta:+.4f}). По CV {'выбран кандидат' if report['selected_candidate'] else 'сохранён бейзлайн'}. "
            "Результат test не использовался для выбора параметров. Перенос настроек на собственную модель "
            "не гарантирует улучшения: реализации и оптимизация различаются. "
            "Один отложенный тест не является доказательством статистической значимости различий.")
