"""Permanent recovery for Privacy_Aware_IDS_Research_01.
Run with %run -i after mounting Drive. No automatic training or overwrites.
"""
import os, sys, json, time, warnings, random, gc, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score
project_root = Path('/content/drive/MyDrive/Privacy_Aware_IDS_Research')
assert project_root.is_dir(), 'Mount Google Drive first.'
inference_dir = project_root / 'experiments/service_inference'
checkpoint_dir = inference_dir / 'checkpoints'
prediction_dir = inference_dir / 'predictions'
log_dir = inference_dir / 'logs'
for directory in (checkpoint_dir, prediction_dir, log_dir):
    assert directory.is_dir(), str(directory)
original_checksums = pd.read_csv(project_root / 'validation/Dataset_Checksums.csv')
for row in original_checksums.to_dict('records'):
    path = project_root / 'datasets' / row['Filename']
    assert path.stat().st_size == int(row['Size_Bytes']), str(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['SHA256'], str(path)
print('DATASET INTEGRITY: PASS')


import pandas as pd
import numpy as np
import warnings
import random
import ast
import time
import gc
import json

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

SEED = 42

np.random.seed(SEED)
random.seed(SEED)

train_df = pd.read_csv(
    project_root / "datasets" /
    "UNSW_NB15_training-set.csv"
)

X_service = train_df.drop(
    columns=["id", "attack_cat", "label", "service"]
)

y_service = train_df["service"].astype(str)

service_classes = sorted(y_service.unique().tolist())

assert len(train_df) == 175341
assert X_service.shape[1] == 41
assert len(service_classes) == 13

print("INFERENCE DATASET RESTORED")
print("-" * 55)
print("Training records:", len(train_df))
print("Eligible predictors:", X_service.shape[1])
print("Service categories:", len(service_classes))
print("Random seed:", SEED)
print("\nDATASET RECOVERY: PASS")

partition_df = pd.read_csv(
    project_root / "validation" /
    "Group_Validation_Assignments.csv",
    dtype={"Predictor_Group": str}
)

assert len(partition_df) == len(train_df)

assert np.array_equal(
    partition_df["Record_Index"].to_numpy(),
    np.arange(len(train_df))
)

assert np.array_equal(
    partition_df["Service_Label"].astype(str).to_numpy(),
    y_service.to_numpy()
)

assert np.array_equal(
    partition_df["Security_Label"].to_numpy(),
    train_df["label"].to_numpy()
)

validation_splits = []

for fold in range(1, 6):

    train_idx = np.flatnonzero(
        partition_df["Validation_Fold"].to_numpy() != fold
    )

    val_idx = np.flatnonzero(
        partition_df["Validation_Fold"].to_numpy() == fold
    )

    train_groups = set(
        partition_df.iloc[train_idx]["Predictor_Group"]
    )

    val_groups = set(
        partition_df.iloc[val_idx]["Predictor_Group"]
    )

    assert not train_groups.intersection(val_groups)

    validation_splits.append(
        (train_idx, val_idx)
    )

    print(
        f"Fold {fold}: "
        f"Training={len(train_idx)} | "
        f"Validation={len(val_idx)} | "
        "Overlap=0"
    )

assert sorted(np.concatenate([
    val_idx for _, val_idx in validation_splits
]).tolist()) == list(range(len(train_df)))

print("\nVALIDATION PARTITION RECOVERY: PASS")

inference_partitions = partition_df.copy()
service_labels = list(service_classes)


schedule_path = (
    project_root / "experiments" /
    "Service_Inference_Experiment_Schedule.json"
)

assert schedule_path.exists()

inference_schedule = pd.read_json(schedule_path)



tracker_files = list(
    inference_dir.rglob("*Tracker*.csv")
)

if not tracker_files:
    tracker_files = [
        p for p in inference_dir.rglob("*.csv")
        if "tracker" in p.name.lower()
    ]

print("EXPERIMENT TRACKER RECOVERY")
print("-" * 55)

for path in tracker_files:
    print(path)

assert len(tracker_files) == 1

tracker_path = tracker_files[0]

print("\nTracker restored:", tracker_path.exists())

def create_inference_preprocessor(X, model_name):

    categorical_cols = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_cols = [
        col for col in X.columns
        if col not in categorical_cols
    ]

    numerical_transformer = (
        StandardScaler()
        if model_name == "Logistic Regression"
        else "passthrough"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_transformer,
                numerical_cols
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ],
        remainder="drop"
    )

    return preprocessor

def calculate_inference_metrics(actual, predicted, labels):

    if len(actual) == 0:
        return {
            "Records": 0,
            "Accuracy": np.nan,
            "Balanced_Accuracy": np.nan,
            "Macro_Precision": np.nan,
            "Macro_Recall": np.nan,
            "Macro_F1": np.nan,
            "Weighted_F1": np.nan
        }

    return {
        "Records": len(actual),

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            actual, predicted
        ),

        "Macro_Precision": precision_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Macro_Recall": recall_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Weighted_F1": f1_score(
            actual, predicted,
            average="weighted",
            zero_division=0
        )
    }

def create_inference_model(model_name):

    if model_name == "Logistic Regression":

        return LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        )

    elif model_name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

def run_inference_experiment(experiment):

    experiment_id = experiment["Experiment_ID"]
    fold = int(experiment["Fold"])
    configuration = experiment["Configuration"]
    model_name = experiment["Model"]
    features = experiment["Features"]
    penalty = float(experiment["Lambda"])

    checkpoint_path = (
        Path(checkpoint_dir) /
        f"{experiment_id}.json"
    )

    prediction_path = (
        Path(prediction_dir) /
        f"{experiment_id}.csv"
    )

    # Recover original validation partition

    fold_assignments = inference_partitions[
        "Validation_Fold"
    ].to_numpy()

    train_idx = np.flatnonzero(
        fold_assignments != fold
    )

    val_idx = np.flatnonzero(
        fold_assignments == fold
    )

    # Prevent repetition of completed experiments

    if checkpoint_path.exists() and prediction_path.exists():

        with open(checkpoint_path) as file:
            saved_result = json.load(file)

        saved_predictions = pd.read_csv(prediction_path)

        if (
            saved_result["Experiment_ID"] == experiment_id
            and saved_result["Records"] == len(val_idx)
            and saved_result["Features"] == features
            and np.array_equal(
                saved_predictions["Record_Index"].to_numpy(),
                val_idx
            )
            and np.array_equal(
                saved_predictions["Actual_Service"].to_numpy(),
                train_df.iloc[val_idx]["service"].to_numpy()
            )
        ):
            print(f"SKIPPED: {experiment_id}")
            return saved_result

    # Verify feature integrity

    assert "service" not in features
    assert "label" not in features
    assert "attack_cat" not in features
    assert "id" not in features

    assert len(features) == len(set(features))
    assert len(features) == experiment["Feature_Count"]

    # Verify group separation

    train_groups = set(
        inference_partitions.iloc[train_idx][
            "Predictor_Group"
        ]
    )

    val_groups = set(
        inference_partitions.iloc[val_idx][
            "Predictor_Group"
        ]
    )

    assert train_groups.isdisjoint(val_groups)

    # Prepare predictors and target

    X_train_inf = train_df.iloc[train_idx][features]
    X_val_inf = train_df.iloc[val_idx][features]

    y_train_inf = train_df.iloc[train_idx]["service"]
    y_val_inf = train_df.iloc[val_idx]["service"]

    # Preprocessing

    start = time.perf_counter()

    preprocessor = create_inference_preprocessor(
        X_train_inf,
        model_name
    )

    X_train_processed = preprocessor.fit_transform(
        X_train_inf
    )

    X_val_processed = preprocessor.transform(
        X_val_inf
    )

    preprocessing_time = time.perf_counter() - start

    # Model training

    model = create_inference_model(model_name)

    start = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model.fit(
            X_train_processed,
            y_train_inf
        )

    training_time = time.perf_counter() - start

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    # Prediction

    start = time.perf_counter()

    predictions = model.predict(X_val_processed)

    prediction_time = time.perf_counter() - start

    # Primary performance metrics

    results = calculate_inference_metrics(
        y_val_inf,
        predictions,
        service_labels
    )

    # Known-service sensitivity evaluation

    known_mask = y_val_inf.to_numpy() != "-"

    known_labels = [
        label for label in service_labels
        if label != "-"
    ]

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="y_pred contains classes not in y_true"
        )

        known_metrics = calculate_inference_metrics(
            y_val_inf.to_numpy()[known_mask],
            predictions[known_mask],
            known_labels
        )

    for key, value in known_metrics.items():

        results[f"Known_{key}"] = value

    # Record experiment metadata

    results.update({

        "Experiment_ID": experiment_id,
        "Fold": fold,
        "Configuration": configuration,
        "Lambda": penalty,
        "Model": model_name,

        "Original_Features": len(features),
        "Encoded_Features":
            X_train_processed.shape[1],

        "Features": features,

        "Training_Records": len(train_idx),

        "Preprocessing_Time_s":
            preprocessing_time,

        "Training_Time_s":
            training_time,

        "Prediction_Time_s":
            prediction_time,

        "Convergence_Warning":
            convergence_warning,

        "Training_Warnings": " | ".join(
            str(w.message) for w in caught
        ),

        "Known_Predicted_Unspecified": int(
            (predictions[known_mask] == "-").sum()
        )

    })

    # Save individual predictions

    prediction_df = pd.DataFrame({

        "Experiment_ID": experiment_id,
        "Record_Index": val_idx,

        "Actual_Service":
            y_val_inf.to_numpy(),

        "Predicted_Service":
            predictions,

        "Known_Service":
            known_mask

    })

    assert len(prediction_df) == len(val_idx)

    prediction_temp = prediction_path.with_suffix(
        ".csv.tmp"
    )

    prediction_df.to_csv(
        prediction_temp,
        index=False
    )

    os.replace(
        prediction_temp,
        prediction_path
    )

    # Convert NumPy values for JSON storage

    clean_results = {

        key: value.item()
        if isinstance(value, np.generic)
        else value

        for key, value in results.items()

    }

    # Save checkpoint after predictions

    checkpoint_temp = checkpoint_path.with_suffix(
        ".json.tmp"
    )

    with open(checkpoint_temp, "w") as file:

        json.dump(
            clean_results,
            file,
            indent=4,
            allow_nan=False
        )

    os.replace(
        checkpoint_temp,
        checkpoint_path
    )

    print(f"COMPLETED: {experiment_id}")

    print(
        f"Accuracy: {results['Accuracy']:.4f} | "
        f"Macro F1: {results['Macro_F1']:.4f} | "
        f"Known-service accuracy: "
        f"{results['Known_Accuracy']:.4f}"
    )

    print("Checkpoint saved.")

    return clean_results

def run_inference_batch(model_name, max_runs=None):

    batch = inference_schedule[
        inference_schedule["Model"] == model_name
    ].copy()

    completed = 0
    skipped = 0
    failed = 0

    batch_start = time.time()

    print("SERVICE INFERENCE EXPERIMENT BATCH")
    print("-" * 60)
    print("Model:", model_name)
    print("Scheduled experiments:", len(batch))

    for position, (_, experiment) in enumerate(
        batch.iterrows(), start=1
    ):

        experiment_id = experiment["Experiment_ID"]

        checkpoint_path = (
            checkpoint_dir / f"{experiment_id}.json"
        )

        if checkpoint_path.exists():

            skipped += 1

            print(
                f"[{position}/{len(batch)}] "
                f"SKIPPED: {experiment_id}"
            )

            continue

        if max_runs is not None and completed >= max_runs:
            break

        print(
            f"\n[{position}/{len(batch)}] "
            f"{experiment_id}"
        )

        try:

            result = run_inference_experiment(
                experiment
            )

            assert checkpoint_path.exists(), (
                "Checkpoint was not found after execution."
            )

            completed += 1

        except Exception as error:

            failed += 1

            print("EXPERIMENT FAILED")
            print("Experiment:", experiment_id)
            print("Error:", str(error))

            break

        finally:

            gc.collect()

    elapsed = time.time() - batch_start

    print("\nBATCH EXECUTION SUMMARY")
    print("-" * 60)
    print("Model:", model_name)
    print("New experiments completed:", completed)
    print("Previously completed:", skipped)
    print("Failed experiments:", failed)
    print("Elapsed minutes:", round(elapsed / 60, 2))


# Validate saved results against the original schedule and predictions.
assert len(inference_schedule) == 130 and inference_schedule.Experiment_ID.is_unique
assert inference_schedule.Model.value_counts().to_dict() == {'Logistic Regression':65,'Random Forest':65}
assert set(inference_schedule.Fold) == set(range(1,6))
expected_ids = set(inference_schedule.Experiment_ID)
completed_ids = set()
invalid_checkpoints = {}
missing_ids = set()
checkpoint_records = []
for _, exp in inference_schedule.iterrows():
    eid = exp.Experiment_ID
    features = exp.Features
    assert isinstance(features,list) and len(features)==len(set(features))==exp.Feature_Count
    assert set(features) <= set(X_service.columns)
    cp = checkpoint_dir / f'{eid}.json'
    pp = prediction_dir / f'{eid}.csv'
    if not cp.exists() and not pp.exists():
        missing_ids.add(eid)
        continue
    try:
        record = json.loads(cp.read_text())
        pred = pd.read_csv(pp)
        tr, va = validation_splits[int(exp.Fold)-1]
        assert record['Experiment_ID']==eid and record['Features']==features
        for key in ('Fold','Configuration','Lambda','Model'):
            assert record[key]==exp[key], key
        assert record['Original_Features']==len(features)
        assert record['Training_Records']==len(tr) and record['Records']==len(va)
        assert np.array_equal(pred.Record_Index.to_numpy(),va)
        assert pred.Experiment_ID.eq(eid).all()
        actual = y_service.iloc[va].to_numpy()
        predicted = pred.Predicted_Service.to_numpy()
        assert np.array_equal(pred.Actual_Service.to_numpy(),actual)
        assert set(predicted)<=set(service_labels)
        known = actual!='-'
        assert np.array_equal(pred.Known_Service.to_numpy(),known)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='y_pred contains classes not in y_true')
            metrics = calculate_inference_metrics(actual,predicted,service_labels)
            metrics.update({'Known_'+k:v for k,v in calculate_inference_metrics(actual[known],predicted[known],[s for s in service_labels if s!='-']).items()})
        for key,value in metrics.items():
            assert np.isclose(record[key],value,rtol=0,atol=1e-9), key
        assert record['Known_Predicted_Unspecified']==int((predicted[known]=='-').sum())
        completed_ids.add(eid)
        checkpoint_records.append(record)
    except Exception as exc:
        invalid_checkpoints[eid] = f'{type(exc).__name__}: {exc}'
unexpected_ids = ({p.stem for p in checkpoint_dir.glob('*.json')} | {p.stem for p in prediction_dir.glob('*.csv')}) - expected_ids
inference_results_df = pd.DataFrame(checkpoint_records)
print('\nSERVICE INFERENCE RECOVERY AUDIT')
print('Expected:',len(expected_ids))
print('Verified:',len(completed_ids))
print('Missing:',len(missing_ids))
print('Invalid:',len(invalid_checkpoints),invalid_checkpoints)
print('Unexpected:',len(unexpected_ids),sorted(unexpected_ids))
if not inference_results_df.empty:
    print(inference_results_df.Model.value_counts())
assert not invalid_checkpoints and not unexpected_ids, 'Inspect audit before resuming; no files changed.'
# Preserve the original batch engine but prevent use after a failed audit.
_original_run_inference_batch = run_inference_batch
def run_inference_batch(model_name,max_runs=None):
    assert not invalid_checkpoints and not unexpected_ids
    return _original_run_inference_batch(model_name,max_runs)
print('RECOVERY: PASS')
print('No training started. No existing results overwritten.')
