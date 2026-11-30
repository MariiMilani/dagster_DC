import os
import joblib
import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from dagster import (
    Definitions,
    asset,
    AssetExecutionContext,
    define_asset_job,
    ScheduleDefinition,
    AutomationCondition
)

DATA_DIR = "/opt/dagster/app/data"


# Observador do Kaggle
@asset(group_name="ingestion")
def kaggle_student_impact(context: AssetExecutionContext) -> pd.DataFrame:
    DATASET_HANDLE = "laveshjadon/ai-impact-on-students"
    FILE_NAME = "ai_student_impact_dataset (1).csv"

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        DATASET_HANDLE,
        FILE_NAME,
    )

    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, "ai_student_impact.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    context.log.info(f"Dados salvos em {output_path}")
    context.add_output_metadata({
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "saved_to": output_path,
    })

    return df


# Treina modelo com o df
@asset(
    group_name="training",
    automation_condition=AutomationCondition.eager()
)
def train_gbr_model(context: AssetExecutionContext, kaggle_student_impact):
    df = pd.read_csv(f"{DATA_DIR}/ai_student_impact.csv")
    context.log.info(f"CSV carregado: {len(df)} linhas, {len(df.columns)} colunas")

    # Codificando as variáveis
    dict_year_study = {
        "Freshman": 1, "Sophomore": 2, "Junior": 3, "Senior": 4, "Graduate": 5,
    }
    dict_prompt_skill = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
    dict_paid_subscription = {True: 0, False: 1}
    dict_burnout_risk = {"Low": 0, "Medium": 1, "High": 2}

    df["Year_of_Study"] = df["Year_of_Study"].map(dict_year_study)
    df["Prompt_Engineering_Skill"] = df["Prompt_Engineering_Skill"].map(dict_prompt_skill)
    df["Paid_Subscription"] = df["Paid_Subscription"].map(dict_paid_subscription)
    df["Burnout_Risk_Level"] = df["Burnout_Risk_Level"].map(dict_burnout_risk)

    mapped_cols = [
        "Year_of_Study",
        "Prompt_Engineering_Skill",
        "Paid_Subscription",
        "Burnout_Risk_Level",
    ]
    for col in mapped_cols:
        if df[col].isna().any():
            raise ValueError(
                f"Valores não mapeados encontrados em '{col}': "
                f"{df[col].dropna().unique().tolist()}"
            )

    dummies = pd.get_dummies(
        df["Institutional_Policy"],
        prefix="Policy",
        drop_first=True,
        dtype=int,
    )
    df = pd.concat([df, dummies], axis=1)

    # Colunas não utilizadas
    df.drop(
        columns=[
            "Student_ID",
            "Major_Category",
            "Primary_Use_Case",
            "Institutional_Policy",
        ],
        inplace=True,
    )

    # Inicio da modelagem
    X = df.drop(columns=["Skill_Retention_Score"])
    y = df["Skill_Retention_Score"]

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.1,
        random_state=42,
    )

    r2_scores = cross_val_score(model, X, y, cv=10, scoring="r2", n_jobs=-1)
    mse_scores = -cross_val_score(
        model, X, y, cv=10, scoring="neg_mean_squared_error", n_jobs=-1
    )

    r2_mean = r2_scores.mean()
    r2_std = r2_scores.std()
    mse_mean = mse_scores.mean()

    context.log.info(
        f"R²: {r2_mean:.4f} ± {r2_std:.4f} | "
        f"MSE: {mse_mean:.4f}"
    )
    context.add_output_metadata({
        "r2_cv_mean": float(r2_mean),
        "r2_cv_std": float(r2_std),
        "mse_cv_mean": float(mse_mean),
        "num_features": X.shape[1],
        "num_rows": len(X),
        "cv_folds": 10,
    })

    model.fit(X, y)
    context.log.info("Modelo treinado em 100% dos dados para salvamento.")

    # Salvando o modelo
    os.makedirs(DATA_DIR, exist_ok=True)
    model_path = f"{DATA_DIR}/gbr_model.joblib"
    joblib.dump(model, model_path)

    return model_path


# Schedule
kaggle_load_job = define_asset_job(
    name="kaggle_load_job",
    selection=["kaggle_student_impact"],
)

kaggle_daily_schedule = ScheduleDefinition(
    job=kaggle_load_job,
    cron_schedule="0 6 * * *",
    name="kaggle_daily_refresh",
)

defs = Definitions(
    assets=[kaggle_student_impact, train_gbr_model],
    schedules=[kaggle_daily_schedule],
)
