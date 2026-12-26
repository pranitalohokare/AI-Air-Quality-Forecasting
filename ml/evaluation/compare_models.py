"""Build the model comparison table, plots and report from saved results. Trains nothing."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_collection.check_openaq import ML_DIR

RESULTS = ML_DIR / "evaluation" / "results"
PLOTS = RESULTS / "plots"
MODELS = ["baseline", "random_forest", "xgboost"]
KEYS = ["issue_time", "target_time", "location_id", "actual"]


def load_metrics():
    parts = [pd.read_csv(RESULTS / f"{n}_metrics.csv", dtype={"location_id": str})
             for n in ("random_forest", "xgboost")]
    return pd.concat(parts, ignore_index=True)


def load_predictions(pollutant, day):
    rf = pd.read_csv(RESULTS / "predictions" / f"rf_{pollutant}_day{day}.csv")
    xg = pd.read_csv(RESULTS / "predictions" / f"xgb_{pollutant}_day{day}.csv")
    merged = rf.merge(xg.drop(columns=["target_time", "actual"]),
                      on=["issue_time", "location_id"], validate="one_to_one")
    if not len(merged) == len(rf) == len(xg):
        raise ValueError(f"{pollutant} day {day}: the two models were scored on different rows")
    merged["target_time"] = pd.to_datetime(merged["target_time"], utc=True)
    return merged


def markdown_table(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=130)
    plt.close(fig)


def scatter_and_residuals(pollutant):
    d = load_predictions(pollutant, 1)
    limit = d["actual"].quantile(0.99)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for column, model in enumerate(["random_forest", "xgboost"]):
        top, bottom = axes[0][column], axes[1][column]
        top.scatter(d["actual"], d[model], s=3, alpha=0.15)
        top.plot([0, limit], [0, limit], color="black", linewidth=1)
        top.set(title=f"{pollutant} day 1: {model}", xlabel="actual", ylabel="predicted",
                xlim=(0, limit), ylim=(0, limit))
        bottom.scatter(d[model], d["actual"] - d[model], s=3, alpha=0.15)
        bottom.axhline(0, color="black", linewidth=1)
        bottom.set(xlabel="predicted", ylabel="residual (actual - predicted)",
                   ylim=(-limit, limit))
    save(fig, f"{pollutant}_actual_vs_predicted.png")


def forecast_chart(pollutant):
    d = load_predictions(pollutant, 1)
    station = d["location_id"].value_counts().index[0]
    daily = (d[d["location_id"] == station].set_index("target_time")
             [["actual", "random_forest", "xgboost"]].resample("D").mean())
    fig, ax = plt.subplots(figsize=(10, 4))
    for column in daily:
        ax.plot(daily.index, daily[column], label=column)
    ax.set(title=f"{pollutant}: daily means of day-1 forecasts, station {station}",
           ylabel="concentration")
    ax.legend()
    fig.autofmt_xdate()
    save(fig, f"{pollutant}_forecast_comparison.png")


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    overall = metrics[metrics["location_id"] == "ALL"]
    table = overall.pivot(index=["pollutant", "day"], columns="model",
                          values=["mae", "rmse", "r2"])
    flat = table.copy()
    flat.columns = [f"{m}_{model}" for m, model in flat.columns]
    flat.round(2).to_csv(RESULTS / "model_comparison.csv")

    pollutants = list(overall["pollutant"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
    for ax, p in zip(axes.flat, pollutants):
        table["mae"].loc[p][MODELS].plot.bar(ax=ax, legend=False, rot=0, title=p)
        ax.set(xlabel="forecast day", ylabel="MAE")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(PLOTS / "mae_by_forecast_day.png", dpi=130)
    plt.close(fig)

    times = (overall[overall["model"] != "baseline"]
             .groupby("model")["train_seconds"].median())
    fig, ax = plt.subplots(figsize=(5, 4))
    times.plot.bar(ax=ax, rot=0, ylabel="median seconds per model", title="Training time")
    save(fig, "training_time.png")

    for p in ("pm25", "pm10"):
        if p in pollutants:
            scatter_and_residuals(p)
            forecast_chart(p)

    lines = ["# Model comparison", "",
             "Test period: forecasts made from 1 October 2026. Lower MAE and RMSE are better.", ""]
    for metric in ("mae", "rmse", "r2"):
        lines += [f"## {metric.upper()}", "",
                  markdown_table(table[metric][MODELS].round(2).reset_index()), ""]
    total = len(table)
    for metric in ("mae", "rmse"):
        rf = int((table[metric]["xgboost"] < table[metric]["random_forest"]).sum())
        base = int((table[metric]["xgboost"] < table[metric]["baseline"]).sum())
        lines.append(f"- XGBoost has lower {metric.upper()} than Random Forest in {rf} of {total} "
                     f"cases, and lower than the baseline in {base} of {total}.")
    lines += [f"- Median training time: Random Forest {times['random_forest']:.1f} s, "
              f"XGBoost {times['xgboost']:.1f} s (measured on one laptop).", "",
              "## Limitations", "",
              "- The test period does not cover a full year.",
              "- Settings were chosen on PM2.5 day 1 only: 3 candidates for Random Forest, "
              "4 for XGBoost.",
              "- Weather inputs are modelled forecasts, not station measurements.",
              "- Each forecast time is scored at one randomly chosen lead hour per forecast day."]
    (RESULTS / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report and plots in {RESULTS}")


if __name__ == "__main__":
    main()
