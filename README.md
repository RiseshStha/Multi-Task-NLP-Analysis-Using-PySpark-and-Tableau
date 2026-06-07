# Stack Overflow Question Intelligence

Multi-task NLP analysis using PySpark and Tableau for the StackSample dataset.

This project runs a big-data analytics pipeline over Stack Overflow question data. It cleans and joins the raw CSV files, exports exploratory analysis tables, trains classification and regression models, runs LDA topic modelling, and generates final charts for reporting or Tableau.

## Project Structure

```text
Project/
|-- Data/                         # Raw dataset files, ignored by Git
|   |-- Questions.csv
|   |-- Answers.csv
|   `-- Tags.csv
|-- Outputs/                      # Generated CSV, Parquet, and plot outputs
|   |-- Plots/
|   `-- questions_clean.parquet/
|-- phase0_setup.py               # Load, clean, join, and export Parquet
|-- phase1_eda.py                 # Exploratory analysis CSV exports
|-- phase2_classification.py      # Random Forest tag classification
|-- phase3_regression_lda.py      # Score regression and LDA topic modelling
|-- generate_plots.py             # Final Matplotlib/Seaborn charts
|-- .gitignore
`-- README.md
```

## Requirements

- Java JDK 8
- Apache Spark 3.5.x
- Python 3.10+
- Hadoop winutils on Windows
- Tableau Desktop/Public for dashboard work

Install the Python packages:

```bash
pip install pyspark pandas numpy matplotlib seaborn
```

## Dataset

Download the StackSample dataset from Kaggle and place the files in `Data/`:

- `Questions.csv`
- `Answers.csv`
- `Tags.csv`

The current scripts use `Questions.csv` and `Tags.csv` for the analysis pipeline. `Answers.csv` is kept with the dataset for completeness.

## Run From Scratch

Run these commands from the project root in this order:

```bash
python phase0_setup.py
python phase1_eda.py
python phase2_classification.py
python phase3_regression_lda.py
python generate_plots.py
```

Each phase overwrites its generated outputs, so rerunning the full sequence refreshes the final CSVs, Parquet data, and charts.

## Outputs

The pipeline writes generated files under `Outputs/`, including:

- `questions_clean.parquet/`
- EDA CSVs such as `top_tags.csv`, `avg_score_by_tag.csv`, and `questions_per_year.csv`
- Model CSVs such as `classification_metrics.csv`, `confusion_matrix.csv`, `regression_metrics.csv`, and `lda_topics.csv`
- Final PNG charts under `Outputs/Plots/`

## Tableau

Use the CSV files in `Outputs/` as Tableau data sources. Useful dashboard inputs include:

- EDA: `top_tags.csv`, `avg_score_by_tag.csv`, `questions_per_year.csv`
- Model performance: `confusion_matrix.csv`, `per_class_accuracy.csv`, `regression_predictions.csv`, `lda_topics.csv`

## Notes

`Data/` and `Outputs/` are ignored by Git because they contain large raw and generated files. The repository now keeps only the runnable source scripts and project documentation.
