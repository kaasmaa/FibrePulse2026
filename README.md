# FiberPulse — FTTH/GPON predictive fault analysis

**Live demo:** https://kaasmaa.github.io/FibrePulse2026/

Single-page PWA (works offline after the first visit) that analyses the monthly
Rx-power history of ONTs (8 months per subscriber), flags subscribers at risk,
groups collective PON faults, and exports CSV / NMS-JSON / PDF reports.
Languages: Arabic · French · English.

## Files
| File | Purpose |
|---|---|
| `index.html` | the app: trend/threshold rules, CUSUM change-points, PON-group correlation, Kaplan–Meier, ROI model |
| `manifest.json`, `sw.js`, `icon-*.png` | PWA install + offline support |
| `fp_common.py`, `baselines.py`, `train_lstm.py` | ML experiments: classical baselines and a BiLSTM on identical, leakage-free CV splits |
| `backend/`, `docker-compose.yml`, `Dockerfile` | optional API prototype (FastAPI + TimescaleDB), not required for the experiments |

## CSV format
`subscriber_id, month_1 … month_8 (Rx in dBm), actual_failure (0/1)`
Optional columns: `group_id, fiber_length_km, splitter_ratio`

## Run the experiments
```bash
pip install -r requirements.txt
python baselines.py --csv data.csv --input-months 6      # classical baselines
python train_lstm.py --csv data.csv --smoke              # quick environment check
python train_lstm.py --csv data.csv --input-months 6     # BiLSTM + permutation importance
```
`--input-months K` uses only the first K months (early-warning setting).
`--group-cv` keeps every PON group inside a single fold.

## Status and limitations
- The in-app engine is rule-based; it is not a trained model.
- The BiLSTM pipeline is written; results on real operator data are still pending.
- Reported metrics depend on how `actual_failure` is defined by the data provider.
  That definition (time window, source system) must be documented before any publication.
- Using all 8 months is a detection task. Early warning (first 4-6 months) is the harder setting.
- Without coordinates or fault-position labels, the map and location error shown for CSV input are placeholders.

## Data policy
Operator data is **not** part of this repository. Never commit subscriber data to this public repo.

---
**ملخص بالعربية:** تطبيق ويب يحلّل قراءات الإشارة الشهرية للمشتركين ويكشف المشتركين المعرّضين للعطل.
ملفات بايثون لتجارب التعلّم الآلي (LSTM ومقارنة مع طرق كلاسيكية). بيانات المشغّل غير موجودة هنا ولا تُرفع أبدًا على هذا المستودع.
