# Stock Price Prediction using Twitter Dataset

A desktop application (Python + Tkinter) that extracts sentiment from daily news/tweet text
(VADER, optionally spaCy) and uses it to predict a stock index closing price with four regression models.

## Run
1. Install Python 3.9+ and the libraries:  `pip install -r requirements.txt`
2. Double-click `run.bat` (or run `python StockPricePrediction.py`).
3. Click **Run Full Pipeline** for a one-click demo, or use steps 1-5 in the sidebar.

## Project structure
```
StockPricePrediction.py   entry point
run.bat                   Windows launcher
app/config.py             paths, colours, constants
app/data.py               dataset loading + sentiment extraction (with cache)
app/models.py             SVM, Random Forest, Linear Regression, Gradient Boosting, metrics
app/graphs.py             catalogue of 32 independent graphs
app/ui.py                 the Tkinter interface
Dataset/tweets_dataset.csv   source data (3653 days, 2007-2016)
model/data.csv            cached sentiment features for the first 600 rows
```

## Features
* **Workflow sidebar** - Load, Preprocess, Prepare & Split, Train, Explore. Steps unlock in order and show a tick when done.
* **Graph gallery** - every graph can be opened on its own. Click one to view it alone, Ctrl/Shift-click to compare
  several side by side, double-click to open in its own window, or select a whole category.
  Save the current view, or save all graphs as PNG files.
* **Overview** - summary cards, model table (RMSE, MAE, R2, MAPE, training time), automatic insights.
* **Dataset explorer** - search tweets/dates, see the full text and sentiment of any day.
* **Predictions** - per-model table of original vs predicted prices (sortable); export to CSV.
* **Live Predictor** - type any headline, get its sentiment scores and a predicted closing price.
* **Settings** - rows to load, test-set size, random seed, adj_price on/off, models and their main parameters.
* Background processing keeps the window responsive during sentiment extraction and training.

## Important note for your viva / report
In this dataset `adj_close_price` is identical to `closing_price` on every row. If it is used as an input feature
the models are effectively given the answer (Linear Regression reaches RMSE 0). Untick
**Include adj_price** in Settings to evaluate what tweet sentiment alone can do: R2 then falls to about zero,
meaning daily sentiment explains very little of the index level. Both results are worth reporting.

Scalers are fitted on the training split only (no information from the test set), so numbers differ slightly
from the original version of this project.

## Troubleshooting
* `ModuleNotFoundError` - run `pip install -r requirements.txt`.
* "vaderSentiment is not installed" - `pip install vaderSentiment` (needed for the Live Predictor, and for step 2 when no cache applies).
* `python` not recognised - reinstall Python and tick "Add Python to PATH", or use `py StockPricePrediction.py`.
