import os
import sys
import time

import pandas as pd


if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "Outputs") + os.sep
PARQUET_PATH = os.path.join(OUTPUT_DIR, "questions_clean.parquet")

SAMPLE_SIZE = int(os.environ.get("MULTITASK_SAMPLE_SIZE", "100000"))
VOCAB_SIZE = int(os.environ.get("MULTITASK_VOCAB_SIZE", "12000"))
WORD2VEC_DIM = int(os.environ.get("MULTITASK_WORD2VEC_DIM", "48"))
RF_TREES = int(os.environ.get("MULTITASK_RF_TREES", "25"))
TOP_TAGS = ["python", "javascript", "java", "c#", "php", "android", "html", "jquery", "c++", "ios"]


def save_metrics(filename, rows):
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, filename), index=False)


print("STARTING UNIFIED MULTI-TASK NLP PIPELINE")
global_start = time.time()
os.makedirs(OUTPUT_DIR, exist_ok=True)

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, element_at, expm1, log1p, udf
    from pyspark.sql.types import StringType
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.clustering import LDA
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
    from pyspark.ml.feature import (
        CountVectorizer,
        IDF,
        StopWordsRemover,
        StringIndexer,
        Tokenizer,
        VectorAssembler,
        Word2Vec,
    )
    from pyspark.ml.regression import LinearRegression
except ImportError as exc:
    print(f"[CRITICAL ERROR] PySpark MLlib import failed: {exc}")
    sys.exit(1)


spark = (
    SparkSession.builder.appName("StackOverflow_Unified_MultiTask_NLP")
    .master("local[*]")
    .config("spark.driver.memory", "6g")
    .config("spark.sql.shuffle.partitions", "80")
    .config("spark.driver.extraJavaOptions", "-Dfile.encoding=UTF-8")
    .getOrCreate()
)

try:
    print(f"Loading cleaned parquet: {PARQUET_PATH}")
    df_raw = spark.read.parquet(PARQUET_PATH)
    total_rows = df_raw.count()
    sample_fraction = min(1.0, SAMPLE_SIZE / float(total_rows))
    df_base = (
        df_raw.select("Id", "text", "Score", "text_length", "tag_list")
        .na.drop(subset=["text", "Score", "text_length", "tag_list"])
        .sample(withReplacement=False, fraction=sample_fraction, seed=42)
        .limit(SAMPLE_SIZE)
        .withColumn("primary_tag", element_at(col("tag_list"), 1))
        .withColumn("text_length_double", col("text_length").cast("double"))
        .withColumn("score_double", col("Score").cast("double"))
    )
    df_base.cache()
    base_count = df_base.count()
    print(f"Shared multi-task sample: {base_count} rows")

    print("\nSTEP 1: FITTING SHARED NLP FEATURE PIPELINE")
    tokenizer = Tokenizer(inputCol="text", outputCol="tokens")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    domain_stopwords = [
        "use",
        "used",
        "using",
        "want",
        "need",
        "know",
        "like",
        "get",
        "one",
        "code",
        "file",
        "error",
        "work",
        "make",
        "way",
        "also",
        "would",
        "could",
        "run",
        "try",
        "line",
        "set",
        "value",
        "add",
        "new",
        "see",
        "help",
        "following",
        "example",
        "please",
        "thanks",
        "question",
    ]
    remover.setStopWords(list(set(remover.getStopWords() + domain_stopwords)))

    count_vectorizer = CountVectorizer(
        inputCol="filtered_tokens",
        outputCol="term_count_features",
        vocabSize=VOCAB_SIZE,
        minDF=3.0,
    )
    idf = IDF(inputCol="term_count_features", outputCol="tfidf_features", minDocFreq=3)
    word2vec = Word2Vec(
        inputCol="filtered_tokens",
        outputCol="embedding_features",
        vectorSize=WORD2VEC_DIM,
        minCount=5,
        maxIter=3,
        seed=42,
    )

    shared_nlp_pipeline = Pipeline(stages=[tokenizer, remover, count_vectorizer, idf, word2vec])
    shared_nlp_model = shared_nlp_pipeline.fit(df_base)
    df_nlp = shared_nlp_model.transform(df_base)
    df_nlp.cache()
    df_nlp.count()

    vocabulary = shared_nlp_model.stages[2].vocabulary
    save_metrics(
        "nlp_feature_summary.csv",
        [
            {"feature": "Tokenizer output", "value": "tokens"},
            {"feature": "StopWordsRemover output", "value": "filtered_tokens"},
            {"feature": "TF-IDF vocabulary size", "value": len(vocabulary)},
            {"feature": "Word2Vec embedding dimensions", "value": WORD2VEC_DIM},
            {"feature": "Shared sample rows", "value": base_count},
        ],
    )
    print("Saved NLP feature summary with tokenizer, TF-IDF, and Word2Vec details.")

    print("\nSTEP 2: TASK A - PRIMARY TAG CLASSIFICATION")
    df_class = df_nlp.filter(col("primary_tag").isin(TOP_TAGS))
    train_cls, test_cls = df_class.randomSplit([0.8, 0.2], seed=42)
    label_indexer = StringIndexer(inputCol="primary_tag", outputCol="label", handleInvalid="skip")
    classifier_assembler = VectorAssembler(
        inputCols=["tfidf_features", "embedding_features", "text_length_double"],
        outputCol="classification_features",
    )
    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="classification_features",
        numTrees=RF_TREES,
        maxDepth=8,
        subsamplingRate=0.8,
        seed=42,
    )
    classification_pipeline = Pipeline(stages=[label_indexer, classifier_assembler, rf])
    classification_model = classification_pipeline.fit(train_cls)
    cls_predictions = classification_model.transform(test_cls)
    cls_predictions.cache()
    cls_predictions.count()

    labels = classification_model.stages[0].labels
    prediction_to_tag = {float(i): label for i, label in enumerate(labels)}

    @udf(returnType=StringType())
    def prediction_label(prediction):
        if prediction is None:
            return "unknown"
        return prediction_to_tag.get(float(prediction), "unknown")

    cls_predictions = cls_predictions.withColumn("predicted_tag", prediction_label(col("prediction")))
    multiclass_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    cls_accuracy = multiclass_eval.evaluate(cls_predictions, {multiclass_eval.metricName: "accuracy"})
    cls_f1 = multiclass_eval.evaluate(cls_predictions, {multiclass_eval.metricName: "f1"})
    save_metrics(
        "multitask_classification_metrics.csv",
        [
            {"metric": "Accuracy", "value": cls_accuracy},
            {"metric": "F1 Score", "value": cls_f1},
        ],
    )
    cls_predictions.select("Id", "primary_tag", "predicted_tag", "label", "prediction").limit(5000).toPandas().to_csv(
        os.path.join(OUTPUT_DIR, "multitask_classification_results.csv"),
        index=False,
    )
    print(f"Classification complete. Accuracy={cls_accuracy:.4f}, F1={cls_f1:.4f}")

    print("\nSTEP 3: TASK B - SCORE REGRESSION")
    df_reg = df_nlp.filter(col("score_double") >= 0).withColumn("log_score", log1p(col("score_double")))
    train_reg, test_reg = df_reg.randomSplit([0.8, 0.2], seed=42)
    regression_assembler = VectorAssembler(
        inputCols=["tfidf_features", "embedding_features", "text_length_double"],
        outputCol="regression_features",
    )
    lr = LinearRegression(
        labelCol="log_score",
        featuresCol="regression_features",
        maxIter=10,
        regParam=0.1,
        elasticNetParam=0.5,
    )
    regression_pipeline = Pipeline(stages=[regression_assembler, lr])
    regression_model = regression_pipeline.fit(train_reg)
    reg_predictions = (
        regression_model.transform(test_reg)
        .withColumn("predicted_score", expm1(col("prediction")))
        .withColumn("actual_score", col("score_double"))
    )
    reg_predictions.cache()
    reg_predictions.count()

    reg_eval = RegressionEvaluator(labelCol="log_score", predictionCol="prediction")
    reg_rmse = reg_eval.evaluate(reg_predictions, {reg_eval.metricName: "rmse"})
    reg_r2 = reg_eval.evaluate(reg_predictions, {reg_eval.metricName: "r2"})
    save_metrics(
        "multitask_regression_metrics.csv",
        [
            {"metric": "RMSE (log scale)", "value": reg_rmse},
            {"metric": "R2 Score", "value": reg_r2},
        ],
    )
    reg_predictions.select("Id", "actual_score", "predicted_score", "log_score", "prediction").limit(5000).toPandas().to_csv(
        os.path.join(OUTPUT_DIR, "multitask_regression_predictions.csv"),
        index=False,
    )
    print(f"Regression complete. RMSE={reg_rmse:.4f}, R2={reg_r2:.4f}")

    print("\nSTEP 4: TASK C - LDA TOPIC MODELLING")
    lda = LDA(k=10, maxIter=5, featuresCol="term_count_features", optimizer="online", seed=42)
    lda_model = lda.fit(df_nlp)
    lda_topics = lda_model.describeTopics(maxTermsPerTopic=10).collect()
    topic_rows = []
    for topic in lda_topics:
        topic_number = topic["topic"]
        for rank, (term_index, weight) in enumerate(zip(topic["termIndices"], topic["termWeights"]), 1):
            topic_rows.append(
                {
                    "topic_number": topic_number,
                    "rank": rank,
                    "word": vocabulary[term_index],
                    "weight": float(weight),
                }
            )
    save_metrics("multitask_lda_topics.csv", topic_rows)
    lda_perplexity = lda_model.logPerplexity(df_nlp)
    save_metrics("multitask_lda_metrics.csv", [{"metric": "Log Perplexity", "value": lda_perplexity}])
    print(f"LDA complete. Log perplexity={lda_perplexity:.4f}")

    print("\n" + "=" * 60)
    print("UNIFIED MULTI-TASK NLP PIPELINE COMPLETE")
    print("=" * 60)
    print("- Shared NLP stages: Tokenizer -> StopWordsRemover -> CountVectorizer -> IDF -> Word2Vec")
    print("- Task A: primary tag classification")
    print("- Task B: community score regression")
    print("- Task C: LDA topic modelling")
    print(f"- Total runtime: {time.time() - global_start:.2f} seconds")
finally:
    try:
        df_base.unpersist()
        df_nlp.unpersist()
    except Exception:
        pass
    spark.stop()
