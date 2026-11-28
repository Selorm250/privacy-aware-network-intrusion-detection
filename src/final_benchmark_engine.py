"""Original Stage 36 engine, extracted from notebook; only project path made portable.
Run via run_final_benchmark.py, not by importing this module.
"""
import pandas as pd
import numpy as np
import json
import hashlib
import time
import gc
import warnings
import os

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(os.environ.get("IDS_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()

BASE = ROOT / "experiments" / "final_benchmark"

for folder in [
    "checkpoints",
    "predictions",
    "logs",
    "validation"
]:
    (BASE / folder).mkdir(
        parents=True, exist_ok=True
    )

SEED = 42


def save_json(data, path):

    temp = path.with_suffix(".tmp")

    with open(temp, "w") as f:
        json.dump(
            data, f,
            indent=4,
            allow_nan=False
        )

    os.replace(temp, path)


def save_csv(data, path):

    temp = path.with_suffix(".tmp")

    data.to_csv(temp, index=False)

    os.replace(temp, path)


# Recover official datasets

train_path = (
    ROOT / "datasets" /
    "UNSW_NB15_training-set.csv"
)

test_path = (
    ROOT / "datasets" /
    "UNSW_NB15_testing-set.csv"
)

checksums = pd.read_csv(
    ROOT / "validation" /
    "Dataset_Checksums.csv"
)

for path in [train_path, test_path]:

    expected = checksums.loc[
        checksums["Filename"] == path.name,
        "SHA256"
    ].iloc[0]

    actual = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert actual == str(expected).strip().lower()

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

assert train_df.shape == (175341, 45)
assert test_df.shape == (82332, 45)

with open(
    BASE /
    "Final_Benchmark_Experiment_Schedule.json"
) as f:
    schedule = json.load(f)

assert len(schedule) == 18

with open(
    ROOT / "feature_assessment" /
    "Final_Benchmark_Feature_Subsets.json"
) as f:
    subsets = json.load(f)

assert len(subsets) == 6

SERVICE_CLASSES = sorted(
    train_df["service"].unique().tolist()
)

KNOWN_CLASSES = [
    x for x in SERVICE_CLASSES if x != "-"
]

assert set(test_df["service"]).issubset(
    SERVICE_CLASSES
)


# Prepare permanent evaluation populations

def prepare_populations():

    masks = pd.DataFrame({
        "Record_Index": np.arange(len(test_df)),
        "Security_Label": test_df["label"],
        "Service_Label": test_df["service"],
        "Known_Service": test_df["service"] != "-"
    })

    common = np.ones(
        len(test_df), dtype=bool
    )

    overlap_rows = []

    for subset in subsets:

        config = subset["Configuration"]
        penalty = subset["Lambda"]
        features = subset["Features"]

        key = f"{config}_L{penalty}"

        assert not set(features).intersection(
            {"id", "label", "attack_cat", "service"}
        )

        train_hash = pd.util.hash_pandas_object(
            train_df[features],
            index=False
        )

        test_hash = pd.util.hash_pandas_object(
            test_df[features],
            index=False
        )

        nonoverlap = ~test_hash.isin(
            train_hash.unique()
        ).to_numpy()

        masks[f"{key}_Nonoverlap"] = nonoverlap

        common &= nonoverlap

        overlap_rows.append({
            "Configuration": config,
            "Lambda": penalty,
            "Feature_Count": len(features),
            "Overlapping_Records":
                int((~nonoverlap).sum()),
            "Nonoverlapping_Records":
                int(nonoverlap.sum()),
            "Overlap_Percent":
                float((~nonoverlap).mean() * 100)
        })

    masks["Common_Nonoverlap"] = common

    assert common.sum() > 0

    populations = {
        "Full": np.ones(len(test_df), dtype=bool),
        "Common_Nonoverlap": common
    }

    for subset in subsets:

        key = (
            f"{subset['Configuration']}"
            f"_L{subset['Lambda']}"
        )

        populations[key] = masks[
            f"{key}_Nonoverlap"
        ].to_numpy()

    summary = []

    for name, mask in populations.items():

        data = test_df.loc[mask]

        known = data[data["service"] != "-"]

        summary.append({
            "Population": name,
            "Records": len(data),
            "Retention_Percent":
                len(data) / len(test_df) * 100,
            "Normal_Records":
                int((data["label"] == 0).sum()),
            "Attack_Records":
                int((data["label"] == 1).sum()),
            "Known_Service_Records": len(known),
            "Known_Service_Classes":
                known["service"].nunique()
        })

    save_csv(
        masks,
        BASE / "validation" /
        "Final_Test_Population_Masks.csv"
    )

    save_csv(
        pd.DataFrame(overlap_rows),
        BASE / "validation" /
        "Table_28_Final_Test_Overlap_Audit.csv"
    )

    save_csv(
        pd.DataFrame(summary),
        BASE / "validation" /
        "Table_29_Final_Test_Population_Summary.csv"
    )

    print("TEST POPULATIONS PREPARED")
    print(pd.DataFrame(summary).to_string(index=False))

    return masks


MASKS = prepare_populations()


# Original model preprocessing

def build_pipeline(X, model_name):

    categorical = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical = [
        c for c in X.columns
        if c not in categorical
    ]

    transformers = []

    if numerical:

        transformers.append((
            "numeric",
            StandardScaler()
            if model_name == "Logistic Regression"
            else "passthrough",
            numerical
        ))

    if categorical:

        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ))

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop"
    )

    if model_name == "Random Forest":

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
            n_jobs=-1
        )

    elif model_name == "Logistic Regression":

        model = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=SEED
        )

    else:

        raise ValueError(model_name)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# Evaluation metrics

def safe_float(value):

    return (
        float(value)
        if np.isfinite(value)
        else None
    )


def detection_metrics(y, pred, prob):

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    return {
        "Records": len(y),
        "Accuracy": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(
            y, pred, zero_division=0
        )),
        "Recall": float(recall_score(
            y, pred, zero_division=0
        )),
        "F1": float(f1_score(
            y, pred, zero_division=0
        )),
        "Macro_F1": float(f1_score(
            y, pred,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )),
        "Balanced_Accuracy": safe_float(
            balanced_accuracy_score(y, pred)
        ) if both_classes else None,
        "FPR": float(fp / (fp + tn))
            if fp + tn else None,
        "FNR": float(fn / (fn + tp))
            if fn + tp else None,
        "ROC_AUC": float(roc_auc_score(y, prob))
            if both_classes else None,
        "Average_Precision":
            float(average_precision_score(y, prob))
            if both_classes else None,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def inference_metrics(y, pred):

    known = y != "-"

    ky = y[known]
    kp = pred[known]

    result = {
        "Records": len(y),
        "Accuracy": float(accuracy_score(y, pred)),
        "Macro_F1": float(f1_score(
            y, pred,
            labels=SERVICE_CLASSES,
            average="macro",
            zero_division=0
        )),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "Known_Records": int(known.sum()),
        "Known_Classes_Present":
            len(np.unique(ky)),
        "Known_Accuracy": None,
        "Known_Macro_F1": None
    }

    if known.sum():

        result["Known_Accuracy"] = float(
            accuracy_score(ky, kp)
        )

        result["Known_Macro_F1"] = float(
            f1_score(
                ky, kp,
                labels=KNOWN_CLASSES,
                average="macro",
                zero_division=0
            )
        )

    return result


# Checkpoint recovery

def completed(experiment):

    eid = experiment["Experiment_ID"]

    checkpoint = (
        BASE / "checkpoints" / f"{eid}.json"
    )

    prediction = (
        BASE / "predictions" / f"{eid}.csv"
    )

    if not checkpoint.exists():
        return False

    if not prediction.exists():
        raise RuntimeError(
            f"Missing prediction file: {eid}"
        )

    with open(checkpoint) as f:
        record = json.load(f)

    assert record["Experiment"] == experiment
    assert len(record["Results"]) == 3

    assert record["Prediction_SHA256"] == (
        hashlib.sha256(
            prediction.read_bytes()
        ).hexdigest()
    )

    return True


def update_tracker():

    tracker = pd.DataFrame(schedule)

    tracker["Status"] = [
        "Completed" if completed(e) else "Pending"
        for e in schedule
    ]

    save_csv(
        tracker.drop(columns=["Features"]),
        BASE /
        "Final_Benchmark_Experiment_Tracker.csv"
    )

    return tracker


# Execute one benchmark experiment

def run_experiment(experiment):

    eid = experiment["Experiment_ID"]

    if completed(experiment):

        print("SKIPPED - already completed:", eid)

        return

    print("\nRUNNING:", eid, flush=True)

    features = experiment["Features"]
    target = experiment["Target"]

    X_train = train_df[features]
    X_test = test_df[features]

    y_train = train_df[target].to_numpy()
    y_test = test_df[target].to_numpy()

    pipeline = build_pipeline(
        X_train,
        experiment["Model"]
    )

    start = time.time()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        pipeline.fit(X_train, y_train)

    training_time = time.time() - start

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    pred = pipeline.predict(X_test)

    prediction_df = pd.DataFrame({
        "Record_Index": np.arange(len(test_df)),
        "Actual": y_test,
        "Predicted": pred
    })

    is_detection = (
        experiment["Task"] == "Intrusion Detection"
    )

    if is_detection:

        classes = pipeline.named_steps[
            "model"
        ].classes_.tolist()

        prob = pipeline.predict_proba(
            X_test
        )[:, classes.index(1)]

        prediction_df["Attack_Probability"] = prob

    key = (
        f"{experiment['Configuration']}"
        f"_L{experiment['Lambda']}"
    )

    populations = {
        "Full": np.ones(len(test_df), dtype=bool),
        "Common_Nonoverlap":
            MASKS["Common_Nonoverlap"].to_numpy(),
        "Configuration_Nonoverlap":
            MASKS[f"{key}_Nonoverlap"].to_numpy()
    }

    results = []

    for population, mask in populations.items():

        if is_detection:

            metrics = detection_metrics(
                y_test[mask],
                pred[mask],
                prob[mask]
            )

        else:

            metrics = inference_metrics(
                y_test[mask],
                pred[mask]
            )

        results.append({
            "Population": population,
            **metrics
        })

    prediction_path = (
        BASE / "predictions" / f"{eid}.csv"
    )

    save_csv(prediction_df, prediction_path)

    checkpoint = {
        "Experiment": experiment,
        "Training_Time_s": training_time,
        "Convergence_Warning": convergence_warning,
        "Training_Warnings": [
            str(w.message) for w in caught
        ],
        "Prediction_SHA256": hashlib.sha256(
            prediction_path.read_bytes()
        ).hexdigest(),
        "Results": results
    }

    save_json(
        checkpoint,
        BASE / "checkpoints" / f"{eid}.json"
    )

    print(
        "COMPLETED:",
        eid,
        "| Training seconds:",
        round(training_time, 2),
        flush=True
    )

    del pipeline
    gc.collect()

    update_tracker()


# Run remaining experiments

def run_benchmark(max_runs=None):

    count = 0

    for experiment in schedule:

        if completed(experiment):
            continue

        if max_runs is not None and count >= max_runs:
            break

        run_experiment(experiment)

        count += 1

    tracker = update_tracker()

    print("\nBENCHMARK STATUS")
    print(tracker["Status"].value_counts())

    if (tracker["Status"] == "Completed").all():

        rows = []

        for experiment in schedule:

            eid = experiment["Experiment_ID"]

            with open(
                BASE / "checkpoints" / f"{eid}.json"
            ) as f:

                checkpoint = json.load(f)

            for result in checkpoint["Results"]:

                rows.append({
                    "Experiment_ID": eid,
                    "Task": experiment["Task"],
                    "Configuration":
                        experiment["Configuration"],
                    "Lambda": experiment["Lambda"],
                    "Model": experiment["Model"],
                    "Feature_Count":
                        experiment["Feature_Count"],
                    "Training_Time_s":
                        checkpoint["Training_Time_s"],
                    "Convergence_Warning":
                        checkpoint["Convergence_Warning"],
                    **result
                })

        final_results = pd.DataFrame(rows)

        assert len(final_results) == 54

        save_csv(
            final_results,
            BASE /
            "Table_30_Final_Benchmark_Results.csv"
        )

        print("\nALL 18 BENCHMARK EXPERIMENTS COMPLETED")
        print("54 population-level results saved.")
        print("STAGE 36: COMPLETE")


print("\nFINAL BENCHMARK ENGINE READY")

tracker = update_tracker()

print(tracker["Status"].value_counts())

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Scheduled experiments:", len(schedule))
