"""
train_lstm.py — Bidirectional LSTM على بيانات المشغّل + تفسير خارج العيّنة
Bidirectional LSTM with leakage-free cross-validation and out-of-sample
permutation importance (optional SHAP).

Usage:
    python train_lstm.py --csv file.csv --smoke                # quick test (~1 min)
    python train_lstm.py --csv file.csv --input-months 6       # early warning (recommended)
    python train_lstm.py --csv file.csv --input-months 8       # detection
Then compare with:  python baselines.py --csv file.csv --input-months 6
Needs: tensorflow numpy pandas scikit-learn   (shap is optional, for --shap)
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

import fp_common as C


def build_model(timesteps, n_features):
    model = keras.Sequential([
        keras.layers.Input(shape=(timesteps, n_features)),
        keras.layers.Bidirectional(keras.layers.LSTM(48, return_sequences=True)),
        keras.layers.Dropout(0.3),
        keras.layers.Bidirectional(keras.layers.LSTM(24)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy")
    return model


def fit_model(x_tr, y_tr, epochs, seed):
    """Train with early stopping on an INNER validation split (the CV test fold
    is never used for stopping or threshold selection)."""
    keras.utils.set_random_seed(seed)
    x_in, x_val, y_in, y_val = train_test_split(
        x_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=seed)
    model = build_model(x_tr.shape[1], x_tr.shape[2])
    pos = max(1, int(y_in.sum()))
    class_weight = {0: 1.0, 1: (len(y_in) - pos) / pos}
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                         restore_best_weights=True)
    model.fit(x_in, y_in, validation_data=(x_val, y_val), epochs=epochs,
              batch_size=32, class_weight=class_weight, callbacks=[stop],
              verbose=0)
    return model, x_val, y_val


def predict(model, x):
    return np.asarray(model.predict(x, verbose=0)).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--input-months", type=int, default=8,
                    help="use only the first K months as input (1..8)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-cv", action="store_true",
                    help="keep each PON group inside a single fold")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny quick run to check the environment")
    ap.add_argument("--shap", action="store_true",
                    help="also try SHAP (GradientExplainer) on the final model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models-dir", default="models")
    a = ap.parse_args()

    df = C.load_csv(a.csv)
    if a.smoke:  # keep every positive (up to 60) + 340 negatives
        pos = df[df.actual_failure == 1].head(60)
        neg = df[df.actual_failure == 0].sample(340, random_state=0)
        df = pd.concat([pos, neg]).reset_index(drop=True)
        a.folds, a.epochs = 2, 3
        print("SMOKE MODE: tiny run, numbers are meaningless.")

    k = a.input_months
    rx = df[C.MONTH_COLS[:k]].values
    y = df["actual_failure"].values
    feats = C.make_features(rx)                       # (N, K, 5)
    groups = df["group_id"].values if (a.group_cv and "group_id" in df) else None
    print(f"\n{len(df)} subscribers | failures {y.sum()} ({y.mean()*100:.1f}%) "
          f"| input months = {k} | folds = {a.folds} "
          f"| group-CV = {groups is not None}\n")

    splits = C.cv_splits(y, groups, a.folds, a.seed)
    fold_m, imp_sum = [], np.zeros((k, feats.shape[2]))
    oof = np.zeros(len(y))

    for i, (tr, te) in enumerate(splits, 1):
        scaler = C.Standardizer().fit(feats[tr])      # fitted on train fold only
        x_tr, x_te = scaler.transform(feats[tr]), scaler.transform(feats[te])
        model, x_val, y_val = fit_model(x_tr, y[tr], a.epochs, a.seed + i)
        thr = C.best_f1_threshold(y_val, predict(model, x_val))
        p_te = predict(model, x_te)
        oof[te] = p_te
        m = C.metrics(y[te], p_te, thr=thr)
        fold_m.append(m)
        imp_sum += C.permutation_importance(
            lambda x: predict(model, x), x_te, y[te],
            n_repeats=1 if a.smoke else 3, seed=a.seed + i)
        print(f"  fold {i}/{len(splits)}: AUC {m['auc']:.3f} | "
              f"PR-AUC {m['pr_auc']:.3f} | F1 {m['f1']:.3f} | "
              f"MCC {m['mcc']:.3f} | thr {thr:.2f}")

    summ = C.summarize(fold_m)
    print("\n── cross-validated result (mean ± std over folds) ──")
    C.print_row(f"BiLSTM (first {k} months)", summ)

    imp = imp_sum / len(splits)                       # (K, F) AUC drop
    by_feat = imp.sum(axis=0)
    by_month = imp.sum(axis=1)
    print("\n── out-of-sample permutation importance (AUC drop) ──")
    for name, v in sorted(zip(C.FEATURE_NAMES, by_feat), key=lambda t: -t[1]):
        print(f"  feature {name:18s} {v:+.4f}")
    for mth, v in enumerate(by_month, 1):
        print(f"  month_{mth}                 {v:+.4f}")

    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(imp, columns=C.FEATURE_NAMES,
                 index=[f"month_{j}" for j in range(1, k + 1)]
                 ).to_csv(f"{a.out}/lstm_perm_importance_K{k}.csv")
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "y_true": y,
                  "prob": oof}).to_csv(f"{a.out}/lstm_oof_K{k}.csv", index=False)
    C.save_json({"input_months": k, "folds": a.folds,
                 "group_cv": groups is not None, "n": int(len(df)),
                 "n_failures": int(y.sum()), "results": summ},
                f"{a.out}/lstm_K{k}.json")

    # final model on all data (for the app / future API)
    scaler = C.Standardizer().fit(feats)
    x_all = scaler.transform(feats)
    final, _, _ = fit_model(x_all, y, a.epochs, a.seed)
    os.makedirs(a.models_dir, exist_ok=True)
    final.save(f"{a.models_dir}/lstm_K{k}.keras")
    C.save_json(scaler.to_dict(), f"{a.models_dir}/scaler_K{k}.json")

    if a.shap:
        try:
            import shap
            bg = x_all[np.random.default_rng(0).choice(len(x_all), 100, replace=False)]
            ex = shap.GradientExplainer(final, bg)
            sv = np.asarray(ex.shap_values(x_all[:200]))
            mean_abs = np.abs(sv).reshape(-1, k, feats.shape[2]).mean(axis=0)
            pd.DataFrame(mean_abs, columns=C.FEATURE_NAMES,
                         index=[f"month_{j}" for j in range(1, k + 1)]
                         ).to_csv(f"{a.out}/lstm_shap_mean_abs_K{k}.csv")
            print(f"  saved -> {a.out}/lstm_shap_mean_abs_K{k}.csv")
        except Exception as exc:  # SHAP + new Keras versions can be fragile
            print(f"  SHAP skipped: {exc}")

    print("\nDone. Compare with:  python baselines.py --csv <file> "
          f"--input-months {k}")


if __name__ == "__main__":
    main()
