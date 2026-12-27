# Educational Attainment and Employment in Türkiye

## Project Overview

This project examines the relationship between educational attainment and employment rates in Türkiye between 2021 and 2025, considering gender and geographical differences.

## Data Sources

Four datasets obtained from TÜİK (Turkish Statistical Institute):

- D1: Population by Completed Level of Education and Sex
- D2: Main Labour Force Indicators by Educational Attainment
- D3: Regional Labour Force Indicators
- D4: Provincial Employment Rates

## Repository Structure

| File or Folder | Description |
|---|---|
| `data/` | Original datasets |
| `processed_data/` | Cleaned and harmonized datasets |
| `report_results/` | Statistical analysis results |
| `Week12_Final.py` | Data preparation and predictive modelling |
| `report_analysis.py` | Numerical reproduction of report analyses |
| `model_rows.csv` | Final modelling dataset |
| `scores.csv` | Model evaluation metrics |
| `validation_cases.csv` | Validation predictions |
| `test_cases.csv` | Test predictions |
| `requirements.txt` | Required Python libraries |

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run data preprocessing and predictive modelling:

```bash
python Week12_Final.py
```

Reproduce the numerical report analyses:

```bash
python report_analysis.py
```

## Model Evaluation

The dataset contains 324 province-year observations.

- Training: 2022–2023 (162 observations)
- Validation: 2024 (81 observations)
- Test: 2025 (81 observations)

| Model | Validation MAE | Validation MSE |
|---|---:|---:|
| V0 – Baseline | 4.203 | 25.808 |
| V1 – Education | 3.513 | 20.596 |
| V2 – Education and Regional Employment | 2.307 | 9.084 |

The selected V2 model achieved a test MAE of 2.426, MSE of 9.736 and RMSE of 3.120.

The test evaluation is retrospective because 2025 data had already been examined during exploratory data analysis.

## Interactive Dashboard

[View the interactive dashboard](https://serrapeker35.github.io/education-employment-turkiye/)

## Tools and AI Disclosure

Python, pandas, NumPy, SciPy and scikit-learn were used for the analysis.

ChatGPT was used for coding assistance, debugging, interpretation, documentation and dashboard development.

## Data Source

[TÜİK Data Portal](https://data.tuik.gov.tr/)
