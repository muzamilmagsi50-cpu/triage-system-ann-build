"""Train, compare and calibrate the triage risk network (ANN version).

Run from the project root:

    python -m src.train

What happens:
  1. Hold out 20% of the data as a test set that is not touched until the end.
  2. Compare five neural network candidates (different depths, activations,
     regularisation and optimisers) with 5-fold stratified cross-validation on
     the training set. SMOTE sits inside each pipeline, so oversampling only
     ever sees the training folds and validation scores are not inflated.
     Each network trains with mini-batch gradient descent and early stopping
     on its own validation split; the epoch-by-epoch losses are kept.
  3. Wrap the best network in sigmoid (Platt) calibration. Calibration is fitted
     on real, non-oversampled folds so the probabilities match real class rates.
  4. Pick a lower decision threshold for the High tier from out-of-fold
     predictions, because under-triage is the costly mistake in an ED.
  5. Evaluate once on the hold-out set and write a model card with the results,
     the network architecture and its learning curves.

Outputs:
  models/triage_pipeline.joblib  full pipeline (raw features in, probabilities out)
  models/model_card.json         metrics, curves, settings and versions for the admin page
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from src.nn import ANNClassifier
from src.policy import apply_policy, choose_high_threshold
from src.preprocess import (
    CLASS_NAMES,
    DATA_PATH,
    FEATURES,
    build_preprocessor,
    load_dataset,
    split,
)

MODELS_DIR = Path("models")
PIPELINE_PATH = MODELS_DIR / "triage_pipeline.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
SEED = 42
TARGET_HIGH_RECALL = 0.85

# Reference values for a clinically unremarkable adult. Explanations measure how
# far each of the patient's values moves the risk away from this baseline.
REFERENCE_PATIENT = {
    "age": 40,
    "gender": "Female",
    "comorbidity": "None",
    "heart_rate": 75.0,
    "resp_rate": 16.0,
    "systolic_bp": 120.0,
    "spo2": 98.0,
    "temp_c": 37.0,
    "blood_glucose": 100.0,
    "gcs_score": 15,
    "pain_score": 0,
}


def candidate_models() -> dict:
    """Five networks, from a single-layer baseline to a regularised deep MLP.

    Each one pairs an architecture with a different optimiser so the
    comparison also shows how the optimisers behave on this data.
    """
    common = dict(max_epochs=200, patience=20, random_state=SEED)
    return {
        # No hidden layer: multinomial logistic regression trained as a network.
        "Softmax Perceptron · SGD": ANNClassifier(
            hidden_layers=(), optimizer="sgd", learning_rate=0.05, momentum=0.0,
            batch_size=32, **common,
        ),
        "Shallow MLP · SGD + Nesterov": ANNClassifier(
            hidden_layers=(32,), activation="relu", optimizer="sgd", learning_rate=0.02,
            momentum=0.9, nesterov=True, weight_decay=1e-4, lr_schedule="step",
            batch_size=32, **common,
        ),
        "Deep MLP · RMSprop": ANNClassifier(
            hidden_layers=(64, 32), activation="tanh", dropout=0.1, optimizer="rmsprop",
            learning_rate=1e-3, weight_decay=1e-4, lr_schedule="plateau", batch_size=64, **common,
        ),
        "Deep MLP · Adam": ANNClassifier(
            hidden_layers=(128, 64, 32), activation="relu", batch_norm=True, dropout=0.2,
            optimizer="adam", learning_rate=1e-3, weight_decay=1e-4, lr_schedule="plateau",
            batch_size=64, **common,
        ),
        "Deep MLP · AdamW + cosine": ANNClassifier(
            hidden_layers=(128, 64, 32), activation="leaky_relu", batch_norm=True, dropout=0.3,
            optimizer="adamw", learning_rate=2e-3, weight_decay=1e-2, lr_schedule="cosine",
            label_smoothing=0.05, batch_size=64, **common,
        ),
    }


def make_pipeline(estimator) -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("smote", SMOTE(random_state=SEED)),
            ("model", estimator),
        ]
    )


def compare_candidates(X_train, y_train) -> list[dict]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    for name, estimator in candidate_models().items():
        started = time.perf_counter()
        scores = cross_validate(
            make_pipeline(estimator),
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc_ovr", "f1_macro": "f1_macro", "accuracy": "accuracy"},
            return_estimator=True,
            n_jobs=-1,
        )
        nets = [p.named_steps["model"] for p in scores["estimator"]]
        results.append(
            {
                "name": name,
                "optimizer": nets[0].architecture()["optimizer"],
                "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
                "cv_roc_auc_std": float(np.std(scores["test_roc_auc"])),
                "cv_f1_macro": float(np.mean(scores["test_f1_macro"])),
                "cv_accuracy": float(np.mean(scores["test_accuracy"])),
                "mean_epochs": float(np.mean([n.n_epochs_ for n in nets])),
                "parameters": nets[0].architecture()["parameters"],
                # Validation loss per epoch on the first fold, for the convergence chart.
                "val_loss_curve": nets[0].history_["val_loss"],
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"  {name:<30} ROC-AUC {results[-1]['cv_roc_auc']:.4f} "
            f"(+/- {results[-1]['cv_roc_auc_std']:.4f})  macro-F1 {results[-1]['cv_f1_macro']:.4f}  "
            f"~{results[-1]['mean_epochs']:.0f} epochs"
        )
    return sorted(results, key=lambda r: r["cv_roc_auc"], reverse=True)


def evaluate(proba: np.ndarray, y_test, high_threshold: float | None = None) -> dict:
    pred = apply_policy(proba, high_threshold) if high_threshold else proba.argmax(axis=1)
    report = classification_report(
        y_test, pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    # Multiclass Brier score: mean squared error between probabilities and one-hot truth.
    onehot = np.eye(len(CLASS_NAMES))[np.asarray(y_test)]
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    return {
        "roc_auc_ovr": float(roc_auc_score(y_test, proba, multi_class="ovr")),
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "brier": brier,
        "high_risk_recall": float(report["High"]["recall"]),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score", "support")}
            for name in CLASS_NAMES
        },
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def train(csv_path: Path | str = DATA_PATH, quiet: bool = False) -> dict:
    log = (lambda *a: None) if quiet else print
    MODELS_DIR.mkdir(exist_ok=True)

    X, y = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = split(X, y)
    log(f"Training rows: {len(X_train)}  hold-out rows: {len(X_test)}")

    log("\nComparing neural networks with 5-fold cross-validation:")
    leaderboard = compare_candidates(X_train, y_train)
    best = leaderboard[0]
    log(f"\nSelected: {best['name']}")

    log("Calibrating probabilities (sigmoid, 5 folds)...")
    estimator = candidate_models()[best["name"]]
    model = CalibratedClassifierCV(make_pipeline(estimator), method="sigmoid", cv=5)

    # Missing a High-risk patient is far worse than over-triaging a Medium one, so
    # we lower the bar for calling High. The threshold is picked on out-of-fold
    # predictions from the training set, never on the hold-out set.
    log("Choosing the High-risk threshold from out-of-fold predictions...")
    oof = cross_val_predict(
        model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        method="predict_proba", n_jobs=-1,
    )
    high_threshold = choose_high_threshold(oof, y_train, target_recall=TARGET_HIGH_RECALL)
    log(f"  P(High) >= {high_threshold:.2f} is treated as High")

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    metrics_argmax = evaluate(proba, y_test)
    metrics = evaluate(proba, y_test, high_threshold)
    for label, m in (("argmax", metrics_argmax), ("with threshold", metrics)):
        log(
            f"Hold-out ({label:<14}) ROC-AUC {m['roc_auc_ovr']:.4f}  macro-F1 {m['f1_macro']:.4f}  "
            f"High recall {m['high_risk_recall']:.4f}"
        )

    # The calibrated model holds one trained network per calibration fold.
    nets = [c.estimator.named_steps["model"] for c in model.calibrated_classifiers_]
    network = nets[0].architecture()
    network["epochs_run_per_fold"] = [n.n_epochs_ for n in nets]
    network["best_epoch_per_fold"] = [n.best_epoch_ for n in nets]

    card = {
        "model_name": best["name"],
        "model_family": "Artificial Neural Network (multi-layer perceptron)",
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "framework": f"NumPy {np.__version__} network (from scratch)",
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "dataset": {
            "path": str(csv_path),
            "rows": int(len(X)),
            "class_balance": {
                CLASS_NAMES[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()
            },
        },
        "features": FEATURES,
        "class_names": CLASS_NAMES,
        "reference_patient": REFERENCE_PATIENT,
        "leaderboard": leaderboard,
        "network": network,
        "learning_curve": nets[0].history_,
        "high_threshold": high_threshold,
        "target_high_recall": TARGET_HIGH_RECALL,
        "test_metrics": metrics,
        "test_metrics_argmax": metrics_argmax,
    }

    joblib.dump(model, PIPELINE_PATH)
    MODEL_CARD_PATH.write_text(json.dumps(card, indent=2))
    log(f"\nSaved {PIPELINE_PATH} and {MODEL_CARD_PATH}")
    return card


if __name__ == "__main__":
    train()
