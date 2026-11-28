# Bank Marketing Data Analysis

INF-604 Data Analysis I final project by Koy Khem Vatheka (2024569).

This project explores a Portuguese bank's term-deposit marketing data and compares two simple classification models. The main focus is data quality, preprocessing and exploratory data analysis.

## Files

- `Bank_Marketing_INF604.ipynb` — analysis and results
- `make_figures.py` — recreates the figures used in the report (run `python make_figures.py`)
- `bank-additional-full.csv` — dataset (41,188 records)
- `requirements.txt` — Python packages needed to run the notebook

## Run the notebook

Install the packages with `pip install -r requirements.txt`. Keep `bank-additional-full.csv` in the notebook's working directory, then run the notebook cells in order.

The notebook creates an 80/20 split of the labeled data. It excludes call duration and other current-campaign fields from the models, since those values may not be available before a call. The random split is a simple evaluation and may not reflect performance on a future campaign.

## Data and references

The data was downloaded from [Kaggle: Bank Marketing](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing). The [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) includes this 41,188-row version and lists a Creative Commons Attribution 4.0 International license. The dataset description requests citation of the following paper:

Moro, S., Cortez, P., and Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*. https://doi.org/10.1016/j.dss.2014.03.001

Dataset citation: Moro, S., Rita, P., and Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.
