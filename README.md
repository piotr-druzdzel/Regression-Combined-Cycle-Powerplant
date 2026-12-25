# What drives the output of a combined-cycle power plant?

[![CI](https://github.com/piotr-druzdzel/Regression-Combined-Cycle-Powerplant/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Regression-Combined-Cycle-Powerplant/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**A compact regression study of 9,527 hourly readings from one gas-and-steam power plant: how well its output can be predicted from the weather, how far a random split can be trusted, and how many megawatts each degree of heat costs.**

![Scatter plot of net electrical output against ambient temperature for every hour: the output falls steadily as the temperature rises, and the exhaust vacuum rises with the temperature.](images/temperature.png)

A combined-cycle plant burns gas in gas turbines and runs a steam turbine on their exhaust heat. At full load, its output depends on the air the gas turbines take in and on how well the steam condenser is cooled. The [notebook](power_output_regression.ipynb) predicts the net hourly output from four readings (ambient temperature, ambient pressure, relative humidity and the exhaust vacuum of the steam turbine), checks its errors on days it has not seen, and measures what the output depends on.

## In short

1. **Temperature sets the output.** With the other readings held constant, the output changes by −1.97 MW per °C (95% interval −2.06 to −1.88), 0.43% of the average output per degree. From a cool to a hot hour that adds up to −43 MW; the next most important reading, the exhaust vacuum, accounts for −10 MW.
2. **A degree costs more in the cold than in the heat:** −2.5 MW per °C (−2.8 to −2.2) at 10 °C, but only −0.7 MW per °C (−0.9 to −0.5) at 30 °C.
3. **A random split flatters flexible models.** Hours that share a vacuum reading come from the same days. With whole days held out, XGBoost at its default settings goes from an RMSE of 3.17 MW to 4.66 MW, no better than a straight line. Smooth additive splines are the most accurate model on unseen days, together with shallow boosted trees.
4. **The model is accurate to about 1% of the output.** On days it has not seen, half of the hours are predicted within ±2.8 MW and 95% within ±8.0 MW; the RMSE is 0.9% of the average output.
5. **The largest misses are not the weather.** All 15 misses over 20 MW are shortfalls, of up to 47 MW. Something in the plant, not the air, cost that power.

## 1. Temperature sets the output

![Four panels on the same scale: the effect on the output falls by 43 MW across the range of temperature, by 10 MW across the range of the exhaust vacuum, by 6 MW across humidity, and changes by 2 MW across ambient pressure.](images/effects.png)

The additive-splines model fits one smooth curve per reading, so each curve is that reading's effect with the other three held constant. From the 5th to the 95th percentile of each reading, temperature moves the output by −43 MW, the exhaust vacuum by −10 MW, humidity by −6 MW and ambient pressure by +2 MW. Warm air is less dense, so the gas turbines move less mass; a poorer condenser vacuum (a higher exhaust pressure) costs the steam turbine.

The linear model condenses the temperature effect into one number: −1.97 MW per °C, with a 95% interval of −2.06 to −1.88. Temperature and vacuum rise together (warm weather also cools the condenser less well), so the output on temperature alone, with the other readings free to move with it, changes by −2.17 MW per °C.

## 2. A degree costs more in the cold than in the heat

![Line chart of the change in output per extra degree against temperature, with a 95% band: about −2.5 MW at 10 °C, −1.8 MW at 20 °C and −0.7 MW at 30 °C; the linear model's −1.97 is a flat line through the middle.](images/temperature-slope.png)

The slope of the temperature curve is not constant. It is −2.5 MW per °C (−2.8 to −2.2) at 10 °C, −1.8 MW per °C (−2.0 to −1.6) at 20 °C, and −0.7 MW per °C (−0.9 to −0.5) at 30 °C. The three intervals do not overlap, so the flattening is not noise. The data do not say why hot hours lose less. Cooling of the gas turbines' inlet air in hot weather, common in plants of this kind, would have this effect; only the plant's operating records could confirm it.

## 3. A random split flatters flexible models

The data have no timestamps, but the exhaust vacuum keeps a trace of time: 634 distinct readings among 9,527 hours, with a median of 16 hours sharing each one. Hours that share a reading have almost the same atmospheric pressure (median spread 0.8 mbar), while hours whose reading differs by at most 0.25 cm Hg do not (4.3 mbar). Pressure changes slowly with the weather, so these hours most likely come from the same day or few days.

![Two histograms of the spread of atmospheric pressure: narrow for hours that share a vacuum reading, wide for hours with a nearby but different reading.](images/same-days.png)

A random split therefore puts hours of the same day on both sides, and a flexible model can recognise the day instead of learning the plant. Each model is scored both ways, with 5-fold cross-validation repeated 3 times: 15 folds per model and scheme. For scale, always predicting the average output gives an RMSE of 17.0 MW.

![Dot plot of RMSE per fold: on a random split the boosted trees look best (3.17 and 3.64 MW); on unseen days every model lands between 4.27 and 4.66 MW, with the additive splines and the shallow trees best.](images/validation.png)

| Model | Random split | Unseen days |
|:---|---:|---:|
| Average | 17.04 ± 0.14 | 17.04 ± 0.67 |
| Linear regression | 4.56 ± 0.08 | 4.58 ± 0.18 |
| Additive splines | 4.18 ± 0.09 | 4.27 ± 0.17 |
| Boosted trees, depth 3 | 3.64 ± 0.11 | 4.29 ± 0.16 |
| Boosted trees, XGBoost defaults | 3.17 ± 0.10 | 4.66 ± 0.15 |

<sub>RMSE in MW, mean ± standard deviation over 15 folds. Smaller is better.</sub>

On a random split, the more flexible the model, the better it looks. On unseen days, XGBoost at its default settings loses its lead and lands at the level of the straight line (4.58). The splines beat the straight line in 15 of 15 folds; the shallow boosted trees (4.29) and the splines (4.27) tie, the difference changing sign from fold to fold. The rest of the study uses the splines, because each reading's effect can be read off them as a curve.

## 4. Where the model misses

![Left: mean residual by temperature, U-shaped for the linear model and flat for the splines. Right: histogram of the splines' residuals on a log scale, with a long tail of shortfalls down to −47 MW and none above +20 MW.](images/residuals.png)

- **The straight line misses a curve.** Its residuals form a U over temperature; in hours above 30 °C it under-predicts by 3.3 MW on average. The splines remove that pattern, which is where their gain comes from.
- **The large misses go one way.** All 15 misses over 20 MW are shortfalls, of up to 47 MW, and the 5 largest are all hours under 10 °C, when the plant should run near its best. The weather cannot explain them; a unit below full capacity, a start-up or a fault can, and no weather-based model can predict that. These hours weigh on the RMSE, so a typical hour is predicted better than the RMSE suggests: half within ±2.8 MW.

## Method

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    A["UCI archive<br/>5 sheets with the<br/>same rows, 41<br/>duplicates dropped"] --> D["Hours grouped<br/>by vacuum<br/>reading"]
    D --> E["5 models x<br/>2 schemes,<br/>15 folds each"]
    E --> F["Additive splines:<br/>residuals, effects"]
    F --> G["MW per °C,<br/>days resampled"]
    G ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

| | |
|:---|:---|
| Data | One sheet of the UCI file. The five sheets are the same 9,568 rows in five orders, so stacking them would repeat every hour five times. 41 rows repeat another row exactly and are dropped: 9,527 unique hours |
| Models | Mean baseline, linear regression, additive splines (`SplineTransformer` with 8 knots and `RidgeCV`), XGBoost with 500 trees of depth 3, XGBoost at its defaults |
| Validation | 5-fold cross-validation repeated 3 times, on a random split and with all hours of one vacuum reading held out together (`GroupKFold`); paired fold-by-fold comparisons |
| Effects | Partial dependence of the additive splines; local slopes by central difference |
| Intervals | Bootstrap that resamples whole days (hours sharing a vacuum reading). Resampling single hours would give −2.01 to −1.94 MW per °C for the linear slope, too narrow because hours of one day are not independent |
| Reproducibility | One seed for every split, model and bootstrap; a lockfile for every dependency; `results/metrics.json` holds every number quoted here, and a test checks that this README matches it |

## Limits

- **Days are inferred, not known.** Hours that share a vacuum reading stand in for "the same day". A test on later years would be stricter and might give larger errors.
- **The effects are associations in one plant's history,** not the result of an experiment. Temperature and vacuum move together, and how their effects are split is the model's estimate.
- **Full load only.** The data cover the plant at full load; part-load operation and the hours of the large shortfalls are outside what the model describes.
- **No tuning.** Each model runs with one fixed setting. Tuning the boosted trees on unseen days might gain a little, but their gap to the splines is already within the noise.

## Data

[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant), UCI Machine Learning Repository: 9,568 hourly averages recorded at full load over 2006 to 2011. On the source page: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license."

The data are not part of this repository. On its first run the notebook downloads the archive from UCI, checks the SHA-256 of the spreadsheet, and keeps it in `data/` (ignored by git).

Citation, as the source asks:

> Tüfekci, P. & Kaya, H. (2014). Combined Cycle Power Plant [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5002N.

The dataset was introduced in: P. Tüfekci, "Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods", *International Journal of Electrical Power & Energy Systems* 60 (2014), 126–140, https://doi.org/10.1016/j.ijepes.2014.02.027.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # under a minute, plus the download on the first run; rewrites the charts and results/
make ci           # lint (the notebook included), types and tests
```

Every chart in this README is written by the notebook, so it always matches the code and the data.

## Project structure

```
power_output_regression.ipynb   the analysis
src/ccpp/data.py                download with a checksum, the sheets, the same-rows check
src/ccpp/evaluate.py            spread within groups, day-level bootstrap, partial dependence and slopes
tests/                          tests of the helpers, and that this README quotes the notebook's results
results/metrics.json            every number quoted here, written by the notebook
images/                         the charts above, written by the notebook
data/                           the downloaded dataset (not in git)
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The dataset is not covered by it: the notebook downloads it from the UCI Machine Learning Repository, and it keeps its own licence (CC BY 4.0).
