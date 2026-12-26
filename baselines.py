"""
baselines.py — مقارنة مع طرق كلاسيكية على نفس تقسيمات الـ CV تاع LSTM
Usage:
    python baselines.py --csv your_file.csv
    python baselines.py --csv your_file.csv --input-months 5     # early warning
    python baselines.py --csv your_file.csv --group-cv           # PON groups kept together
Needs only: numpy pandas scikit-learn
"""
import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fp_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--input-months", type=int, default=8,
                    help="use only the first K months as input (1..8)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-cv", action="store_true",
                    help="keep each PON group inside a single fold")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    df = C.load_csv(a.csv)
    k = a.input_months
    rx = df[C.MONTH_COLS[:k]].values
    y = df["actual_failure"].values
    groups = df["group_id"].values if (a.group_cv and "group_id" in df) else None
    print(f"\n{len(df)} subscribers | failures {y.sum()} ({y.mean()*100:.1f}%) "
          f"| input months = {k} | folds = {a.folds} "
          f"| group-CV = {groups is not None}\n")

    summ_x, _ = C.summary_features(rx)
    splits = C.cv_splits(y, groups, a.folds, a.seed)
    results = {}

    def evaluate(name, fit_predict):
        fold_m = []
        for tr, te in splits:
            score, pred = fit_predict(tr, te)
            fold_m.append(C.metrics(y[te], score, pred))
        results[name] = C.summarize(fold_m)
        C.print_row(name, results[name])

    # 1) Fixed engineering rule: Rx <= -28 dBm in the last month
    evaluate("Rule: last Rx <= -28 dBm",
             lambda tr, te: (-rx[te, -1], rx[te, -1] <= C.CRITICAL_DBM))

    # 2) Score = -last Rx, threshold chosen on the training folds
    def last_rx_tuned(tr, te):
        thr = C.best_f1_threshold(y[tr], -rx[tr, -1])
        return -rx[te, -1], (-rx[te, -1]) >= thr
    evaluate("Rule: last Rx (tuned threshold)", last_rx_tuned)

    # 3) Score = degradation slope, threshold chosen on the training folds
    slope = summ_x[:, 1]

    def slope_tuned(tr, te):
        thr = C.best_f1_threshold(y[tr], -slope[tr])
        return -slope[te], (-slope[te]) >= thr
    evaluate("Rule: slope dB/month (tuned)", slope_tuned)

    # 4) Logistic regression on summary features
    def logreg(tr, te):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced",
                                             max_iter=2000))
        m.fit(summ_x[tr], y[tr])
        p_tr = m.predict_proba(summ_x[tr])[:, 1]
        p_te = m.predict_proba(summ_x[te])[:, 1]
        thr = C.best_f1_threshold(y[tr], p_tr)
        return p_te, p_te >= thr
    evaluate("Logistic regression", logreg)

    # 5) Random forest on raw months + summary features
    full_x = np.hstack([rx, summ_x])

    def forest(tr, te):
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced_subsample",
                                   random_state=a.seed, n_jobs=-1)
        m.fit(full_x[tr], y[tr])
        p_te = m.predict_proba(full_x[te])[:, 1]
        # threshold from out-of-bag-free proxy: tune on train predictions of a
        # shallow refit would leak, so use the F1-best threshold on OOF-style
        # train scores from a second, smaller forest
        m2 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                    class_weight="balanced_subsample",
                                    oob_score=True, bootstrap=True,
                                    random_state=a.seed, n_jobs=-1)
        m2.fit(full_x[tr], y[tr])
        thr = C.best_f1_threshold(y[tr], m2.oob_decision_function_[:, 1])
        return p_te, p_te >= thr
    evaluate("Random forest", forest)

    C.save_json({"input_months": k, "folds": a.folds,
                 "group_cv": groups is not None, "n": int(len(df)),
                 "n_failures": int(y.sum()), "results": results},
                f"{a.out}/baselines_K{k}.json")


if __name__ == "__main__":
    main()
