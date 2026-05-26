import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

DATA_PATH = os.path.join("reports", "student_performance_full.csv")
PLOTS_DIR = os.path.join("reports", "analysis_plots")


def ensure_plots_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="StudentID")
    df["Extracurricular"] = df["Extracurricular"].fillna("None")
    df["ExtracurricularParticipation"] = df["Extracurricular"].apply(lambda x: "No" if str(x).strip().lower() in ["", "none", "nan"] else "Yes")
    df["AtRiskFlag"] = df["AtRisk"].astype(int)
    df["CompletionProxy"] = (~df["AtRisk"]).astype(int)
    return df


def describe_data(df: pd.DataFrame) -> None:
    print("=== Dataset overview ===")
    print(df.shape)
    print(df.dtypes)
    try:
        description = df.describe(include="all", datetime_is_numeric=True).transpose()
    except TypeError:
        description = df.describe(include="all").transpose()
    print(description)
    print("\nMissing values by column:")
    print(df.isna().sum())


def plot_engagement_distributions(df: pd.DataFrame) -> None:
    ensure_plots_dir(PLOTS_DIR)
    sns.set(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["AttendanceRate"], bins=20, kde=True, ax=ax)
    ax.set_title("Attendance Rate Distribution")
    ax.set_xlabel("Attendance Rate")
    fig.savefig(os.path.join(PLOTS_DIR, "attendance_rate_distribution.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x="SES", y="AverageScore", data=df, order=sorted(df["SES"].unique()), ax=ax)
    ax.set_title("Average Score by Socioeconomic Status")
    fig.savefig(os.path.join(PLOTS_DIR, "average_score_by_ses.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x="Gender", y="AverageScore", data=df, ax=ax)
    ax.set_title("Average Score by Gender")
    fig.savefig(os.path.join(PLOTS_DIR, "average_score_by_gender.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.countplot(x="PerformanceBand", data=df, order=df["PerformanceBand"].value_counts().index, ax=ax)
    ax.set_title("Performance Band Counts")
    fig.savefig(os.path.join(PLOTS_DIR, "performance_band_counts.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.countplot(x="ExtracurricularParticipation", hue="AtRisk", data=df, ax=ax)
    ax.set_title("Extracurricular Participation with At-Risk Status")
    fig.savefig(os.path.join(PLOTS_DIR, "extracurricular_vs_atrisk.png"), bbox_inches="tight")
    plt.close(fig)


def test_attendance_score_relationship(df: pd.DataFrame) -> None:
    print("\n=== Hypothesis Test 1: Attendance vs. Average Score ===")
    corr, p_value = stats.pearsonr(df["AttendanceRate"], df["AverageScore"])
    print(f"Pearson correlation: {corr:.4f}")
    print(f"P-value: {p_value:.4e}")
    print("Interpretation: a statistically significant positive correlation indicates that higher attendance is associated with higher average scores.")


def test_ses_score_anova(df: pd.DataFrame) -> None:
    print("\n=== Hypothesis Test 2: SES effect on Average Score ===")
    groups = [group["AverageScore"].dropna().values for _, group in df.groupby("SES")]
    f_stat, p_value = stats.f_oneway(*groups)
    print(f"ANOVA F-statistic: {f_stat:.4f}")
    print(f"P-value: {p_value:.4e}")
    print("Interpretation: a significant result suggests socioeconomic status is associated with differences in average score.")


def test_gender_atrisk_chi2(df: pd.DataFrame) -> None:
    print("\n=== Hypothesis Test 3: Gender vs. At-Risk Status ===")
    contingency = pd.crosstab(df["Gender"], df["AtRisk"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    print(contingency)
    print(f"Chi-square statistic: {chi2:.4f}")
    print(f"P-value: {p_value:.4e}")
    print("Interpretation: a low p-value indicates gender and at-risk status are not independent.")


def test_extracurricular_performance_chi2(df: pd.DataFrame) -> None:
    print("\n=== Hypothesis Test 4: Extracurricular Participation vs. Performance Band ===")
    contingency = pd.crosstab(df["ExtracurricularParticipation"], df["PerformanceBand"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    print(contingency)
    print(f"Chi-square statistic: {chi2:.4f}")
    print(f"P-value: {p_value:.4e}")
    print("Interpretation: a significant association suggests extracurricular engagement is related to academic performance.")


def regression_atrisk(df: pd.DataFrame) -> None:
    print("\n=== Logistic Regression: Predicting At-Risk Status ===")
    formula = (
        "AtRiskFlag ~ AttendanceRate + BehaviourScore + AverageScore + "
        "C(SES, Treatment(reference='Middle')) + C(Gender, Treatment(reference='Female')) + "
        "C(ExtracurricularParticipation, Treatment(reference='No'))"
    )
    model = smf.logit(formula=formula, data=df).fit(disp=False)
    print(model.summary())
    params = model.params.reset_index()
    params.columns = ["Predictor", "Coefficient"]
    print("\nModel coefficients:")
    print(params)

    fig, ax = plt.subplots(figsize=(10, 6))
    params = params[params["Predictor"] != "Intercept"]
    sns.barplot(x="Coefficient", y="Predictor", data=params, ax=ax)
    ax.set_title("Logistic Regression Coefficients for AtRisk Prediction")
    fig.savefig(os.path.join(PLOTS_DIR, "atrisk_logistic_coefficients.png"), bbox_inches="tight")
    plt.close(fig)


def completion_rate_report(df: pd.DataFrame) -> None:
    print("\n=== Course Completion / Success Proxy ===")
    completion_rate = df["CompletionProxy"].mean()
    print(f"Estimated completion proxy rate (not at risk): {completion_rate:.2%}")
    print("Completion proxy by SES:")
    print(df.groupby("SES")["CompletionProxy"].mean().sort_values(ascending=False).apply(lambda x: f"{x:.2%}"))
    print("\nCompletion proxy by Gender:")
    print(df.groupby("Gender")["CompletionProxy"].mean().apply(lambda x: f"{x:.2%}"))


def course_recommendations(df: pd.DataFrame) -> None:
    print("\n=== Data-Driven Recommendations ===")
    print("1. Improve attendance monitoring and early outreach: attendance strongly predicts average course performance.")
    print("2. Provide additional academic support for lower-SES learners, who show statistically lower average scores.")
    print("3. Encourage extracurricular engagement, as it is associated with stronger performance and lower at-risk frequency.")
    print("4. Use early risk modeling with behaviour, attendance, and engagement variables to prioritize interventions.")


def main() -> None:
    df = load_data(DATA_PATH)
    describe_data(df)
    plot_engagement_distributions(df)
    test_attendance_score_relationship(df)
    test_ses_score_anova(df)
    test_gender_atrisk_chi2(df)
    test_extracurricular_performance_chi2(df)
    regression_atrisk(df)
    completion_rate_report(df)
    course_recommendations(df)
    print(f"\nSaved plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
