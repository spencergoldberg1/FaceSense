"""Classification metrics from a confusion matrix."""

import torch


def confusion_matrix(targets, predictions, num_classes):
    """Rows are true classes, columns are predicted classes."""
    index = targets * num_classes + predictions
    return torch.bincount(index, minlength=num_classes**2).reshape(num_classes, num_classes)


def summarize(matrix, classes):
    matrix = matrix.double()
    hits = matrix.diag()
    precision = hits / matrix.sum(0).clamp(min=1)
    recall = hits / matrix.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "accuracy": (hits.sum() / matrix.sum().clamp(min=1)).item(),
        "balanced_accuracy": recall.mean().item(),
        "macro_f1": f1.mean().item(),
        "per_class": {
            name: {
                "precision": precision[i].item(),
                "recall": recall[i].item(),
                "f1": f1[i].item(),
                "support": int(matrix[i].sum().item()),
            }
            for i, name in enumerate(classes)
        },
        "confusion_matrix": matrix.long().tolist(),
    }
