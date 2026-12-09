import time
import os
import polars as pl
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import lightgbm as lgb

RAW_CSV_PATH = "data/dataset.csv"
PARQUET_PATH = "steam_reviews_clean.parquet"

timings = {}
total_start = time.perf_counter()

def log_step(name, t_start):
    elapsed = round(time.perf_counter() - t_start, 2)
    timings[name] = elapsed
    print(f"[ГОТОВО] {name:<45} -> {elapsed:>6.2f} с", flush=True)

print("Старт обробки...", flush=True)

# 1. Читання сирого CSV
t0 = time.perf_counter()
df = pl.read_csv(RAW_CSV_PATH, ignore_errors=True)
log_step("1. Читання CSV (6.41 млн рядків)", t0)

# 2. Заповнення пропусків app_name, очищення пустих текстів та дублікатів
t0 = time.perf_counter()
app_mapping = (
    df.filter(pl.col("app_name").is_not_null())
    .group_by("app_id")
    .agg(pl.col("app_name").first().alias("mapped_name"))
)

df_clean = (
    df.join(app_mapping, on="app_id", how="left")
    .with_columns(
        pl.coalesce(["app_name", "mapped_name"]).fill_null("Unknown Game").alias("app_name")
    )
    .drop("mapped_name")
    .filter(
        pl.col("review_text").is_not_null() &
        (pl.col("review_text").str.strip_chars().str.len_chars() > 0)
    )
    .unique()
)
del df
log_step("2. Очищення пропусків та дублікатів", t0)

# 3. Downcasting типів та генерація числових ознак
t0 = time.perf_counter()
df_clean = df_clean.with_columns([
    pl.col("app_id").cast(pl.Int32),
    pl.col("app_name").cast(pl.Categorical),
    pl.when(pl.col("review_score") == 1).then(1).otherwise(0).cast(pl.Int8).alias("target"),
    pl.col("review_votes").clip(lower_bound=0).cast(pl.Int32),
    pl.col("review_text").str.len_chars().cast(pl.Int32).alias("char_len"),
    pl.col("review_text").str.split(" ").list.len().cast(pl.Int32).alias("word_count"),
]).drop("review_score")
log_step("3. Downcasting та генерація числових ознак", t0)

# 4. Запис та читання Parquet
t0 = time.perf_counter()
df_clean.write_parquet(PARQUET_PATH, compression="zstd")
log_step("4. Запис у Parquet (zstd)", t0)

t0 = time.perf_counter()
df_pq = pl.read_parquet(PARQUET_PATH)
del df_clean
log_step("5. Читання з Parquet", t0)

# 5. Векторизація тексту (HashingVectorizer)
t0 = time.perf_counter()
texts = df_pq["review_text"].to_list()
y = df_pq["target"].to_numpy()
num_features = csr_matrix(df_pq.select(["app_id", "review_votes", "char_len", "word_count"]).to_numpy())
rows_count, cols_count = df_pq.shape
del df_pq

vectorizer = HashingVectorizer(n_features=2**14, alternate_sign=False, ngram_range=(1, 1))
X_text = vectorizer.transform(texts)
del texts
X = hstack([num_features, X_text]).tocsr()
del num_features, X_text
log_step("6. Векторизація тексту та формування матриці", t0)

# 6. Поділ на train / test (80/20)
t0 = time.perf_counter()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
del X, y
log_step("7. Поділ train/test (80/20)", t0)

# 7. Моделі
results = {}

# Модель 0: Просте рішення (DummyClassifier)
t0 = time.perf_counter()
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
y_pred_dummy = dummy.predict(X_test)
y_prob_dummy = dummy.predict_proba(X_test)[:, 1]
log_step("8. Модель 0: DummyClassifier (бейзлайн)", t0)
results["DummyClassifier"] = (
    roc_auc_score(y_test, y_prob_dummy),
    average_precision_score(y_test, y_prob_dummy),
    f1_score(y_test, y_pred_dummy)
)

# Модель 1: Лінійна модель (SGDClassifier)
t0 = time.perf_counter()
sgd = SGDClassifier(loss="log_loss", max_iter=15, n_jobs=-1, random_state=42)
sgd.fit(X_train, y_train)
y_pred_sgd = sgd.predict(X_test)
y_prob_sgd = sgd.predict_proba(X_test)[:, 1]
log_step("9. Модель 1: Logistic Regression (SGD)", t0)
results["LogisticRegression"] = (
    roc_auc_score(y_test, y_prob_sgd),
    average_precision_score(y_test, y_prob_sgd),
    f1_score(y_test, y_pred_sgd)
)

# Модель 2: Градієнтний бустинг (LightGBM)
t0 = time.perf_counter()
lgbm = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, n_jobs=-1, random_state=42, verbose=-1)
lgbm.fit(X_train, y_train)
y_pred_lgb = lgbm.predict(X_test)
y_prob_lgb = lgbm.predict_proba(X_test)[:, 1]
log_step("10. Модель 2: LightGBM (100 дерев)", t0)
results["LightGBM"] = (
    roc_auc_score(y_test, y_prob_lgb),
    average_precision_score(y_test, y_prob_lgb),
    f1_score(y_test, y_pred_lgb)
)

total_time = round(time.perf_counter() - total_start, 2)

print("\n" + "="*55)
print(f"ОЧИЩЕНИЙ НАБІР: {rows_count:,} рядків x {cols_count} стовпців")
print(f"ЗАГАЛЬНИЙ ЧАС ПОВНОГО ПАЙПЛАЙНУ: {total_time:.2f} с")
print("="*55)
print("\nМЕТРИКИ МОДЕЛЕЙ НА ТЕСТОВІЙ ВИБІРЦІ (20%):")
print(f"{'Модель':<22} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'F1-score':<8}")
print("-" * 55)
for name, (roc, pr, f1) in results.items():
    print(f"{name:<22} | {roc:<8.4f} | {pr:<8.4f} | {f1:<8.4f}")
