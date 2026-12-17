## How to run

```
pip install -r requirements.txt
python volatility_real_data.py              # downloads fresh data (needs internet)
python volatility_real_data.py --offline    # reruns on the CSV files already in data/
```

It takes about 20–60 seconds. The report goes to `results_real.txt` and the charts to `figures_real/`.

Run it once and keep the `data/` folder. With `--offline`, the results at the defense are exactly the ones in your slides, even though the option quotes change every day.
