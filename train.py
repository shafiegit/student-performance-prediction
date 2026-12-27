"""Rebuild all figures, models and reports. Primary model fixed before testing."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.data import FEATURES, TARGET, MODELS, REPORTS, prepare
from src.model import pipelines, SEED, score, PRIMARY
from src.plots import explore, comparison


def split(d):
    x = d[FEATURES]
    groups = pd.util.hash_pandas_object(x, index=False)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                       .split(x, groups=groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Overlapping input profiles")
    return train, test, groups


def metrics(y, predictions):
    mse = mean_squared_error(y, predictions)
    return dict(MAE=mean_absolute_error(y, predictions), MSE=mse,
                RMSE=np.sqrt(mse), R2=r2_score(y, predictions))


def main():
    d, audit = prepare()
    train, test, groups = split(d)
    a, b = d.iloc[train], d.iloc[test]
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    audit.update(train=len(a), test=len(b), unique_profiles=groups.nunique(),
                 overlap=0, seed=SEED, primary=PRIMARY)
    print(audit, flush=True)
    (REPORTS / "audit.json").write_text(json.dumps(audit, indent=2))
    a.describe().T.to_csv(REPORTS / "summary.csv")
    a.corr(method="spearman").to_csv(REPORTS / "correlations.csv")
    explore(a)
    x, y = a[FEATURES], a[TARGET]
    folds = list(GroupKFold(5).split(x, y, groups.iloc[train]))
    results = {}
    for name, model in pipelines():
        errors = []
        for fit, val in folds:
            fitted = clone(model).fit(x.iloc[fit], y.iloc[fit])
            errors.append(mean_absolute_error(y.iloc[val], score(fitted, x.iloc[val])))
        model.fit(x, y)
        path = MODELS / (name.lower().replace(" ", "_") + ".joblib")
        joblib.dump(model, path, compress=3)
        p = score(model, b[FEATURES])
        np.testing.assert_allclose(p, score(joblib.load(path), b[FEATURES]))
        results[name] = dict(train_MAE=mean_absolute_error(y, score(model, x)),
                             cv_MAE=np.mean(errors), cv_SD=np.std(errors, ddof=1),
                             **metrics(b[TARGET], p))
        if name == PRIMARY:
            weights = dict(zip(model[0].get_feature_names_out(), model[-1].coef_))
            weights["intercept"] = model[-1].intercept_
            (REPORTS / "coefficients.json").write_text(json.dumps(weights, indent=2))
    table = pd.DataFrame.from_dict(results, orient="index")
    table.to_csv(REPORTS / "metrics.csv", index_label="model")
    comparison(table)
    print(table.round(4).to_string())
    baseline = metrics(b[TARGET], b.period_2)
    (REPORTS / "last_grade_baseline.json").write_text(json.dumps(baseline, indent=2))
    print("Last grade baseline", baseline)
    # Keep the same rows but make attendance constant to test timing sensitivity.
    reduced = dict(pipelines())[PRIMARY].fit(x.assign(absences=0), y)
    sensitivity = metrics(b[TARGET], score(reduced, b[FEATURES].assign(absences=0)))
    (REPORTS / "without_absences.json").write_text(json.dumps(sensitivity, indent=2))
    print("Without absences", sensitivity)


if __name__ == "__main__":
    main()
