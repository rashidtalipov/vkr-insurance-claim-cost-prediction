import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

TARGET = "UltimateIncurredClaimCost"
RANDOM_STATE = 42


def _money(x: float) -> str:
    return f"${x:,.2f}"


@st.cache_data(show_spinner=False)
def load_openml_data() -> pd.DataFrame:
    data = fetch_openml(data_id=42876, as_frame=True, parser="auto")
    return data.frame.copy()


def coerce_uploaded_file(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if TARGET not in data.columns:
        raise ValueError(f"В датасете не найдена целевая переменная {TARGET!r}")

    # Datetime feature engineering
    for col in ["DateTimeOfAccident", "DateReported"]:
        if col in data.columns:
            data[col] = pd.to_datetime(data[col], errors="coerce")

    if "DateTimeOfAccident" in data.columns:
        data["AccidentMonth"] = data["DateTimeOfAccident"].dt.month
        data["AccidentDayOfWeek"] = data["DateTimeOfAccident"].dt.dayofweek
        data["AccidentYear"] = data["DateTimeOfAccident"].dt.year

    if "DateTimeOfAccident" in data.columns and "DateReported" in data.columns:
        data["ReportingDelay"] = (data["DateReported"] - data["DateTimeOfAccident"]).dt.days

    data = data.drop(columns=[c for c in ["DateTimeOfAccident", "DateReported"] if c in data.columns])

    # Convert target to numeric and remove invalid rows
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET] >= 0]

    # Remove exact duplicates if any
    data = data.drop_duplicates()

    return data


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # ClaimDescription contains many unique text values.
    # A plain one-hot encoding would create tens of thousands of columns
    # and require tens of GB of RAM. max_categories groups rare values
    # into an infrequent bucket and keeps the app runnable on a laptop.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=30,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

def build_models(use_xgboost: bool = True) -> dict:
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    if use_xgboost and XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=-1,
        )
    return models


@st.cache_resource(show_spinner=False)
def train_models(data: pd.DataFrame, sample_size: int, use_xgboost: bool):
    # Optional sampling for faster interactive work while preserving reproducibility
    if sample_size and sample_size < len(data):
        data = data.sample(n=sample_size, random_state=RANDOM_STATE)

    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = build_models(use_xgboost=use_xgboost)

    fitted_models = {}
    rows = []
    predictions = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(X_train)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred = np.maximum(y_pred, 0)  # insurance payouts cannot be negative

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        rows.append({"Модель": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R²": r2})
        fitted_models[name] = pipe
        predictions[name] = y_pred

    metrics = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_model_name = metrics.iloc[0]["Модель"]

    return {
        "data_used": data,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metrics": metrics,
        "models": fitted_models,
        "predictions": predictions,
        "best_model_name": best_model_name,
    }


def plot_actual_vs_predicted(y_test, y_pred, model_name: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, y_pred, alpha=0.25)
    min_v = min(float(np.min(y_test)), float(np.min(y_pred)))
    max_v = max(float(np.max(y_test)), float(np.max(y_pred)))
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    ax.set_xlabel("Реальные значения")
    ax.set_ylabel("Предсказанные значения")
    ax.set_title(f"{model_name}: предсказания vs реальные значения")
    ax.ticklabel_format(style="plain", axis="both")
    fig.tight_layout()
    return fig


def plot_residuals(y_test, y_pred, model_name: str):
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.25)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Предсказанные значения")
    ax.set_ylabel("Остатки")
    ax.set_title(f"{model_name}: график остатков")
    ax.ticklabel_format(style="plain", axis="both")
    fig.tight_layout()
    return fig


def plot_distribution(y_test, y_pred, model_name: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_test, bins=60, alpha=0.55, label="Реальные")
    ax.hist(y_pred, bins=60, alpha=0.55, label="Предсказанные")
    ax.set_xlabel("Стоимость страхового возмещения")
    ax.set_ylabel("Количество")
    ax.set_title(f"{model_name}: распределение")
    ax.legend()
    ax.ticklabel_format(style="plain", axis="x")
    fig.tight_layout()
    return fig


def get_feature_importance(pipe: Pipeline, X_train: pd.DataFrame) -> pd.DataFrame:
    preprocessor = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array(X_train.columns)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    n = min(len(feature_names), len(importances))
    fi = pd.DataFrame({"feature": feature_names[:n], "importance": importances[:n]})
    return fi.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_feature_importance(fi: pd.DataFrame, model_name: str, top_n: int = 10):
    top = fi.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_xlabel("Важность")
    ax.set_title(f"{model_name}: топ-{top_n} важных признаков")
    fig.tight_layout()
    return fig


def prediction_form(best_model: Pipeline, raw_df: pd.DataFrame):
    st.header("Предсказание стоимости страхового возмещения")
    st.caption("Форма использует лучшую обученную модель и создает одну новую запись на основе введенных параметров.")

    # Representative defaults
    default_row = raw_df.drop(columns=[TARGET]).iloc[0].copy()

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Возраст", min_value=13, max_value=76, value=35)
            gender_options = sorted(raw_df["Gender"].dropna().astype(str).unique().tolist()) if "Gender" in raw_df else ["M", "F"]
            gender = st.selectbox("Пол", gender_options, index=0)
            marital_options = sorted(raw_df["MaritalStatus"].dropna().astype(str).unique().tolist()) if "MaritalStatus" in raw_df else ["S", "M"]
            marital = st.selectbox("Семейное положение", marital_options, index=0)
        with col2:
            weekly_pay = st.number_input("Еженедельная зарплата", min_value=0.0, value=500.0, step=50.0)
            hours = st.number_input("Часов работы в неделю", min_value=0.0, max_value=100.0, value=40.0)
            days = st.number_input("Дней работы в неделю", min_value=0.0, max_value=7.0, value=5.0)
        with col3:
            initial_estimate = st.number_input("Начальная оценка случая", min_value=0.0, value=5000.0, step=500.0)
            dependent_children = st.number_input("Детей на иждивении", min_value=0, max_value=20, value=0)
            dependents_other = st.number_input("Других иждивенцев", min_value=0, max_value=20, value=0)

        part_time_options = sorted(raw_df["PartTimeFullTime"].dropna().astype(str).unique().tolist()) if "PartTimeFullTime" in raw_df else ["F", "P"]
        part_time = st.selectbox("Тип занятости", part_time_options, index=0)

        if "ClaimDescription" in raw_df:
            claim_options = sorted(raw_df["ClaimDescription"].dropna().astype(str).unique().tolist())
            default_claim_index = 0
            claim_description = st.selectbox("Описание заявки", claim_options, index=default_claim_index)
        else:
            claim_description = "Other"

        accident_date = st.date_input("Дата несчастного случая")
        reported_date = st.date_input("Дата сообщения о случае")

        submitted = st.form_submit_button("Предсказать")

    if submitted:
        new_row = default_row.copy()
        for c, v in {
            "Age": age,
            "Gender": gender,
            "MaritalStatus": marital,
            "WeeklyPay": weekly_pay,
            "HoursWorkedPerWeek": hours,
            "DaysWorkedPerWeek": days,
            "InitialCaseEstimate": initial_estimate,
            "DependentChildren": dependent_children,
            "DependentsOther": dependents_other,
            "PartTimeFullTime": part_time,
            "ClaimDescription": claim_description,
            "DateTimeOfAccident": pd.to_datetime(accident_date),
            "DateReported": pd.to_datetime(reported_date),
        }.items():
            if c in new_row.index:
                new_row[c] = v

        new_df = pd.DataFrame([new_row])
        processed_new = preprocess_dataframe(pd.concat([new_df.assign(**{TARGET: 0.0})], ignore_index=True))
        X_new = processed_new.drop(columns=[TARGET])
        pred = float(best_model.predict(X_new)[0])
        pred = max(pred, 0)
        st.success(f"Прогноз итоговой стоимости страхового возмещения: {_money(pred)}")


def analysis_and_model_page():
    st.title("Прогнозирование стоимости страховых выплат")
    st.write(
        "Проект решает задачу регрессии: предсказание `UltimateIncurredClaimCost` "
        "по характеристикам работника, условиям занятости и начальной оценке страхового случая."
    )

    with st.sidebar:
        st.header("Настройки")
        source = st.radio("Источник данных", ["OpenML", "Загрузить CSV"])
        sample_size = st.slider(
            "Размер выборки для обучения",
            min_value=10000,
            max_value=100000,
            value=30000,
            step=10000,
            help="Для быстрой демонстрации можно уменьшить размер выборки. Если ноутбук справляется, можно поставить 100000.",
        )
        use_xgboost = st.checkbox("Обучать XGBoost, если установлен", value=True)

    if source == "OpenML":
        with st.spinner("Загрузка Workers Compensation из OpenML..."):
            raw_df = load_openml_data()
    else:
        uploaded_file = st.file_uploader("Загрузите workers_compensation.csv", type=["csv"])
        if uploaded_file is None:
            st.info("Загрузите CSV-файл или выберите OpenML.")
            return
        raw_df = coerce_uploaded_file(uploaded_file)

    st.subheader("1. Просмотр данных")
    st.write(f"Размер исходного датасета: **{raw_df.shape[0]:,} строк × {raw_df.shape[1]} столбцов**")
    st.dataframe(raw_df.head(), use_container_width=True)

    with st.expander("Информация о признаках"):
        info_df = pd.DataFrame({
            "column": raw_df.columns,
            "dtype": [str(raw_df[c].dtype) for c in raw_df.columns],
            "missing": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
            "missing_%": [float(raw_df[c].isna().mean() * 100) for c in raw_df.columns],
        })
        st.dataframe(info_df, use_container_width=True)

    st.subheader("2. Описательная статистика")
    st.dataframe(raw_df.describe(include="all").T, use_container_width=True)

    data = preprocess_dataframe(raw_df)
    st.subheader("3. Предобработка")
    st.write(
        "Выполнены преобразование дат, создание признаков `AccidentMonth`, `AccidentDayOfWeek`, "
        "`AccidentYear`, `ReportingDelay`, удаление исходных datetime-столбцов, обработка пропусков "
        "и кодирование категориальных признаков внутри ML pipeline."
    )
    st.write(f"Размер после очистки: **{data.shape[0]:,} строк × {data.shape[1]} столбцов**")

    with st.spinner("Обучение моделей..."):
        result = train_models(data, sample_size=min(sample_size, len(data)), use_xgboost=use_xgboost)

    metrics = result["metrics"]
    best_name = result["best_model_name"]
    best_model = result["models"][best_name]
    y_test = result["y_test"]
    y_pred_best = result["predictions"][best_name]

    st.subheader("4. Метрики качества моделей")
    metrics_display = metrics.copy()
    for col in ["MAE", "MSE", "RMSE"]:
        metrics_display[col] = metrics_display[col].map(lambda x: f"{x:,.2f}")
    metrics_display["R²"] = metrics_display["R²"].map(lambda x: f"{x:.4f}")
    st.dataframe(metrics_display, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    best_metrics = metrics.iloc[0]
    c1.metric("Лучшая модель", best_name)
    c2.metric("MAE", _money(best_metrics["MAE"]))
    c3.metric("RMSE", _money(best_metrics["RMSE"]))
    c4.metric("R²", f"{best_metrics['R²']:.4f}")

    st.subheader("5. Визуализация качества")
    plot_model = st.selectbox("Модель для графиков", list(result["models"].keys()), index=list(result["models"].keys()).index(best_name))
    y_pred = result["predictions"][plot_model]

    tab1, tab2, tab3 = st.tabs(["Предсказания vs реальные", "Остатки", "Распределение"])
    with tab1:
        st.pyplot(plot_actual_vs_predicted(y_test, y_pred, plot_model), clear_figure=True)
    with tab2:
        st.pyplot(plot_residuals(y_test, y_pred, plot_model), clear_figure=True)
    with tab3:
        st.pyplot(plot_distribution(y_test, y_pred, plot_model), clear_figure=True)

    st.subheader("6. Важность признаков")
    fi = get_feature_importance(result["models"][plot_model], result["X_train"])
    if fi.empty:
        st.info("Для выбранной модели важность признаков недоступна. Выберите Random Forest или XGBoost.")
    else:
        st.dataframe(fi.head(15), use_container_width=True)
        st.pyplot(plot_feature_importance(fi, plot_model, top_n=10), clear_figure=True)

    prediction_form(best_model, raw_df)


analysis_and_model_page()
