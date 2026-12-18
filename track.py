"""Import the reproducible reports as two MLflow runs without logging ticket text."""

import json
import os

from dataset import REPORTS, ROOT, REVISION


def track():
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    import mlflow

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri())
    )
    mlflow.set_experiment("BANKING77 routing")

    def read(name):
        return json.loads((REPORTS / f"{name}.json").read_text())

    for name, scores in read("metrics").items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(
                dict(
                    dataset=REVISION, seed=42, fitting=9002, validation=1001, test=3080
                )
            )
            mlflow.log_metrics(
                {k: scores[k] for k in ("accuracy", "macro_f1", "errors")}
            )
            bench = read("benchmark")[name]
            mlflow.log_param("device", bench.pop("device"))
            mlflow.log_metrics(bench)
            if name == "MiniLM":
                mlflow.log_params(
                    dict(
                        encoder="all-MiniLM-L6-v2",
                        trainable_blocks=1,
                        head_lr=0.001,
                        encoder_lr=0.00005,
                        batch_size=64,
                    )
                )
                for row in read("training"):
                    mlflow.log_metric(
                        "validation_macro_f1",
                        row["validation_macro_f1"],
                        step=row["epoch"],
                    )
                mlflow.log_metrics(read("audit"))
                mlflow.log_params(
                    {k: v for k, v in read("policy").items() if k != "reference"}
                )
                mlflow.log_artifact(str(REPORTS / "policy.json"))
            else:
                mlflow.log_params(dict(C=8, ngrams="1-2", solver="saga"))
            mlflow.log_dict(scores, "evaluation.json")
            print(name, run.info.run_id)


if __name__ == "__main__":
    track()
