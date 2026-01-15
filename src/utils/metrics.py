from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

@dataclass
class Metrics:
    acc: float
    f1_macro: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    cm: np.ndarray

    def as_dict(self) -> Dict[str, float]:
        return {
            "acc": self.acc,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
        }

def compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int) -> Metrics:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted"))
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return Metrics(
        acc=acc,
        f1_macro=f1_macro,
        f1_weighted=f1_weighted,
        precision_macro=float(p),
        recall_macro=float(r),
        cm=cm,
    )
