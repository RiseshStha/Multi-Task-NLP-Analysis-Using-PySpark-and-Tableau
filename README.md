# Stack Overflow Multi-Task NLP Question Intelligence

Multi-task NLP analysis using PySpark MLlib and Tableau for the StackSample dataset.

This project runs a big-data NLP analytics pipeline over Stack Overflow question text. It cleans and joins the raw CSV files, builds a shared NLP feature representation, and reuses that representation for three tasks: programming tag classification, community score regression, and LDA topic modelling.

The core NLP concepts used in the project are:

- Tokenization with PySpark `Tokenizer`
- Stop-word removal with `StopWordsRemover`
- Bag-of-words term counts with `CountVectorizer`
- TF-IDF weighting with `IDF`
- Word embedding features with `Word2Vec`
- Shared multi-task feature reuse across classification, regression, and topic modelling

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
|-- multitask_nlp_pipeline.py     # Unified shared NLP pipeline for all model tasks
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

Run these commands from the project root in this order for the corrected multi-task NLP version:

```bash
python phase0_setup.py
python phase1_eda.py
python multitask_nlp_pipeline.py
```

The older phase-specific modelling scripts are still kept for traceability:

```bash
python phase2_classification.py
python phase3_regression_lda.py
python generate_plots.py
```

Each phase overwrites its generated outputs, so rerunning the full sequence refreshes the final CSVs, Parquet data, and charts.

## Corrected Multi-Task NLP Design

The corrected model flow is:

```text
Clean Stack Overflow text
        |
        v
Tokenizer -> StopWordsRemover -> CountVectorizer -> IDF -> Word2Vec
        |
        +--> Task A: Random Forest primary tag classification
        +--> Task B: Linear Regression score prediction
        `--> Task C: LDA topic modelling using shared term-count features
```

This design makes the project NLP-based because the models use features derived from question text rather than only metadata. It also makes the project multi-task because classification, regression, and topic modelling all reuse the same fitted text-processing representation.

## Outputs

The pipeline writes generated files under `Outputs/`, including:

- `questions_clean.parquet/`
- EDA CSVs such as `top_tags.csv`, `avg_score_by_tag.csv`, and `questions_per_year.csv`
- Model CSVs such as `classification_metrics.csv`, `confusion_matrix.csv`, `regression_metrics.csv`, and `lda_topics.csv`
- Corrected unified NLP outputs such as `nlp_feature_summary.csv`, `multitask_classification_metrics.csv`, `multitask_regression_metrics.csv`, and `multitask_lda_topics.csv`
- Final PNG charts under `Outputs/Plots/`

## Tableau

Use the CSV files in `Outputs/` as Tableau data sources. Useful dashboard inputs include:

- EDA: `top_tags.csv`, `avg_score_by_tag.csv`, `questions_per_year.csv`
- Model performance: `confusion_matrix.csv`, `per_class_accuracy.csv`, `regression_predictions.csv`, `lda_topics.csv`

