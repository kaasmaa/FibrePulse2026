# Roadmap

## Done
- PWA app (analysis, charts, exports, offline)
- Classical baselines + BiLSTM pipeline (code), identical CV splits, no scaler/threshold leakage

## Next (in order)
1. **Data provenance** — confirm with the operator how the CSV was exported, how `actual_failure` is defined
   (time window, source: EMS/GMAO) and get written permission to publish results.
2. **Baselines** — run `baselines.py` for K = 3..8 months, with and without `--group-cv`.
3. **BiLSTM** — run `train_lstm.py` for K = 4, 5, 6; compare with the baselines on the same folds.
4. **Explainability** — out-of-sample permutation importance (SHAP optional); check it matches field knowledge.
5. **Localisation** — needs OTDR traces or fault-position labels; the current location metric is a placeholder.
6. **Write-up** — protocol, baselines, early-warning results, limitations. Check the literature before claiming novelty.

## Optional
- API prototype in `backend/` (FastAPI + TimescaleDB). Not needed for the experiments above.
