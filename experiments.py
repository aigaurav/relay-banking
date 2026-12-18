"""Read recorded experiments using the lightweight MLflow client."""

import os
from dataset import ROOT


def main():
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    client = MlflowClient(
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri())
    )
    experiment = client.get_experiment_by_name("BANKING77 routing")
    if not experiment:
        raise SystemExit("No experiment found. Run make track first.")
    print(f"{'Model':<10} {'F1':>8} {'p95 ms':>9} {'RSS MiB':>9}  Run")
    for run in client.search_runs([experiment.experiment_id], max_results=20):
        m = run.data.metrics
        if run.info.status == "FINISHED":
            print(
                f"{run.info.run_name:<10} {m['macro_f1']:8.4f} {m['p95_ms']:9.2f} "
                f"{m['peak_rss_mib']:9.1f}  {run.info.run_id}"
            )


if __name__ == "__main__":
    main()
