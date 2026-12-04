"""
Runs the whole project in the right order.

    python run_pipeline.py              -> run every step
    python run_pipeline.py 4 5          -> run only steps 4 and 5
"""
import importlib
import sys
import time

STEPS = {
    1: ("src.step1_clean", "Data cleaning"),
    2: ("src.step2_eda", "Exploratory data analysis"),
    3: ("src.step3_features", "Feature engineering"),
    4: ("src.step4_regression", "Regression models"),
    5: ("src.step5_classification", "Classification models"),
    6: ("src.step6_timeseries", "Time series forecasting"),
    7: ("src.step7_explain", "SHAP & LIME explainability"),
    8: ("src.step8_summary", "Results summary"),
}


def main():
    chosen = [int(a) for a in sys.argv[1:]] or list(STEPS)
    started = time.time()
    for number in chosen:
        module_name, title = STEPS[number]
        print(f"\n{'=' * 60}\nRunning step {number}: {title}\n{'=' * 60}")
        step_start = time.time()
        importlib.import_module(module_name).main()
        print(f"(step {number} took {time.time() - step_start:.0f} seconds)")
    print(f"\nAll done in {(time.time() - started) / 60:.1f} minutes.")
    print("Now start the dashboard with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
