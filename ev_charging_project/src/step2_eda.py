"""
STEP 2 - Exploratory Data Analysis (EDA)
Makes charts (reports/figures) and a short text of insights.
Run:  python -m src.step2_eda
"""
import matplotlib

matplotlib.use("Agg")  # draw charts without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config

sns.set_theme(style="whitegrid")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=120)
    plt.close(fig)


def bar_of_mean(df, col, title, filename, top=15):
    """Average demand for each group (e.g. each location)."""
    data = df.groupby(col)["Demand"].mean().sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=data.values, y=data.index, ax=ax, color="#2a9d8f")
    ax.set_title(title)
    ax.set_xlabel("Average demand per session")
    ax.set_ylabel("")
    save(fig, filename)


def main():
    print("STEP 2: exploratory data analysis")
    df = pd.read_csv(config.CLEAN_FILE, parse_dates=["StartDatetime"])
    df["hour"] = df["StartDatetime"].dt.hour
    df["dayofweek"] = df["StartDatetime"].dt.day_name()
    df["month"] = df["StartDatetime"].dt.to_period("M").dt.to_timestamp()

    # 1. How is Demand distributed?
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["Demand"], bins=50, kde=True, ax=axes[0], color="#264653")
    axes[0].set_title("Distribution of Demand")
    sns.boxplot(x=df["Demand"], ax=axes[1], color="#e9c46a")
    axes[1].set_title("Demand outliers (boxplot)")
    save(fig, "eda_01_demand_distribution.png")

    # 2. Demand by group
    bar_of_mean(df, "ChargerType", "Average demand by charger type", "eda_02_by_charger_type.png")
    bar_of_mean(df, "Location", "Average demand by location", "eda_03_by_location.png")
    bar_of_mean(df, "ChargerCompany", "Average demand by company", "eda_04_by_company.png")

    # 3. Sessions & demand by hour of day
    by_hour = df.groupby("hour").agg(sessions=("Demand", "size"), avg_demand=("Demand", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(by_hour.index, by_hour["sessions"], color="#2a9d8f")
    axes[0].set_title("Number of sessions by hour of day")
    axes[0].set_xlabel("Hour")
    axes[1].plot(by_hour.index, by_hour["avg_demand"], marker="o", color="#e76f51")
    axes[1].set_title("Average demand by hour of day")
    axes[1].set_xlabel("Hour")
    save(fig, "eda_05_by_hour.png")

    # 4. Day of week
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_day = df.groupby("dayofweek")["Demand"].agg(["size", "mean"]).reindex(order)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_day.index, by_day["size"], color="#457b9d")
    ax.set_title("Number of sessions by day of week")
    plt.setp(ax.get_xticklabels(), rotation=30)
    save(fig, "eda_06_by_weekday.png")

    # 5. Monthly trend
    monthly = df.groupby("month")["Demand"].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly.index, monthly.values, marker="o", color="#264653")
    ax.set_title("Total demand per month")
    save(fig, "eda_07_monthly_trend.png")

    # 6. Correlations between numbers
    numeric = df[["Demand", "hour"] + (["Duration"] if "Duration" in df else [])].copy()
    numeric["month_number"] = df["StartDatetime"].dt.month
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, "eda_08_correlation.png")

    # ---------- Insights in plain English ----------
    by_loc = df.groupby("Location")["Demand"].agg(["sum", "mean"])
    by_type = df.groupby("ChargerType")["Demand"].mean()
    by_company = df["ChargerCompany"].value_counts(normalize=True) * 100
    insights = [
        f"Sessions analysed: {len(df):,}  |  Period: {df['StartDatetime'].min().date()} to {df['StartDatetime'].max().date()}",
        f"Average demand per session: {df['Demand'].mean():.2f}  (median {df['Demand'].median():.2f})",
        f"Busiest hour (most sessions): {by_hour['sessions'].idxmax()}:00",
        f"Hour with the highest average demand: {by_hour['avg_demand'].idxmax()}:00",
        f"Busiest day of the week: {by_day['size'].idxmax()}",
        f"Location with the highest TOTAL demand: {by_loc['sum'].idxmax()}",
        f"Location with the highest AVERAGE demand: {by_loc['mean'].idxmax()}",
        f"Lowest-demand location (maybe under-used): {by_loc['sum'].idxmin()}",
        f"Charger type with the highest average demand: {by_type.idxmax()} ({by_type.max():.2f})",
        f"Company with most sessions: {by_company.index[0]} ({by_company.iloc[0]:.1f}% of sessions)",
    ]
    if "Duration" in df.columns:
        insights.append(f"Correlation Duration vs Demand: {df['Duration'].corr(df['Demand']):.2f}")
    print("\nKey insights:")
    for line in insights:
        print("  - " + line)
    (config.REPORTS_DIR / "eda_insights.txt").write_text("\n".join(insights))
    print(f"\nCharts saved in: {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
