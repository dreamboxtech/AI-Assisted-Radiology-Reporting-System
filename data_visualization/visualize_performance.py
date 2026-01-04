import os
import sys
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Reuse your repo inference (most reliable: same preprocessing/model wiring as GUI)
from src.inference import InferenceEngine


# ----------------------------
# Helpers: data discovery
# ----------------------------

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_images_in_class_folders(root: str, class_names: List[str]) -> Tuple[List[str], List[str]]:
    """Tumor-style datasets: root/{ClassName}/*.jpg"""
    paths, labels = [], []
    for cls in class_names:
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for r, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(r, f))
                    labels.append(cls)
    return paths, labels


def list_images_flat_with_csv(root: str, csv_path: str, class_names: List[str]) -> Tuple[List[str], List[str]]:
    """
    Alzheimer-style dataset: images may be flat in folder, labels in CSV one-hot columns.
    CSV columns: filename, <class1>, <class2>, ...
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    # robust column detection
    cols = [c.strip() for c in df.columns]
    df.columns = cols

    if "filename" not in df.columns:
        raise ValueError(f"CSV missing 'filename' column: {csv_path}")

    # Determine class column names (intersection)
    cls_cols = [c for c in class_names if c in df.columns]
    if not cls_cols:
        raise ValueError(f"CSV does not contain expected class columns {class_names}. Found: {df.columns.tolist()}")

    paths, labels = [], []
    for _, row in df.iterrows():
        fn = str(row["filename"])
        # infer label from one-hot
        best_cls = None
        best_val = -1
        for c in cls_cols:
            v = float(row[c])
            if v > best_val:
                best_val = v
                best_cls = c
        if best_cls is None:
            continue

        p = os.path.join(root, fn)
        if os.path.exists(p):
            paths.append(p)
            labels.append(best_cls)
    return paths, labels


def ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)


# ----------------------------
# Plotting
# ----------------------------

def save_confusion_matrix_png(cm: np.ndarray, labels: List[str], title: str, out_path: str) -> None:
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # annotate counts
    thresh = cm.max() * 0.6 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_accuracy_bar_png(per_class_acc: Dict[str, float], title: str, out_path: str) -> None:
    labels = list(per_class_acc.keys())
    values = [per_class_acc[k] for k in labels]

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    ax.bar(labels, values)
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.set_ylabel("Accuracy")
    ax.set_xticklabels(labels, rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def per_class_accuracy(y_true: List[str], y_pred: List[str], class_order: List[str]) -> Dict[str, float]:
    out = {}
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    for c in class_order:
        idx = np.where(y_true == c)[0]
        out[c] = float((y_pred[idx] == c).mean()) if len(idx) else 0.0
    return out


# ----------------------------
# Evaluation core
# ----------------------------

@dataclass
class EvalResult:
    y_true: List[str]
    y_pred: List[str]
    probs: Optional[List[Dict[str, float]]] = None


def eval_with_engine(
    engine: InferenceEngine,
    image_paths: List[str],
    true_labels: List[str],
    mode: str,
) -> EvalResult:
    """
    mode:
      - "tumor": use tumor classifier output labels
      - "alz": use alzheimer classifier output labels
      - "route": use gatekeeper route labels: normal/tumor/alzheimers
    """
    y_pred = []
    probs_list = []

    for p in image_paths:
        res = engine.analyze(p)

        if mode == "route":
            y_pred.append(res.route)
            probs_list.append(res.route_probs)

        elif mode == "tumor":
            if res.final is None:
                y_pred.append("notumor")  # safe fallback
                probs_list.append({})
            else:
                y_pred.append(res.final.label)
                probs_list.append(res.final.probs)

        elif mode == "alz":
            if res.final is None:
                y_pred.append("ND")  # conservative fallback
                probs_list.append({})
            else:
                y_pred.append(res.final.label)
                probs_list.append(res.final.probs)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return EvalResult(y_true=true_labels, y_pred=y_pred, probs=probs_list)


def write_metrics(
    title: str,
    y_true: List[str],
    y_pred: List[str],
    class_order: List[str],
    f,
) -> None:
    f.write(f"\n=== {title} ===\n")
    f.write(f"Overall accuracy: {accuracy_score(y_true, y_pred):.4f}\n\n")
    f.write("Per-class accuracy:\n")
    pca = per_class_accuracy(y_true, y_pred, class_order)
    for k in class_order:
        f.write(f"  {k}: {pca[k]:.4f}\n")
    f.write("\nClassification report:\n")
    f.write(classification_report(y_true, y_pred, labels=class_order, zero_division=0))
    f.write("\n")


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/figures", help="Where PNGs + metrics text will be saved")

    # model paths
    ap.add_argument("--gatekeeper_model", required=True)
    ap.add_argument("--tumor_model", required=True)
    ap.add_argument("--alz_model", required=True)

    # tumor dataset (folder-per-class)
    ap.add_argument("--tumor_val_root", required=True, help="Tumor validation root containing class folders")
    ap.add_argument("--tumor_classes", default="glioma,meningioma,pituitary,notumor")

    # alz dataset (flat + csv)
    ap.add_argument("--alz_val_root", required=True, help="Alzheimer validation images directory")
    ap.add_argument("--alz_val_csv", required=True, help="Alzheimer validation CSV with one-hot labels")
    ap.add_argument("--alz_classes", default="ND,VMD,MD,MoD")

    # optional normal validation set for hierarchical routing
    ap.add_argument("--normal_val_root", default="", help="Optional normal images folder (flat). If omitted, hierarchical uses tumor+alz only.")

    args = ap.parse_args()
    out_dir = args.out_dir
    ensure_dir(out_dir)

    tumor_classes = [c.strip() for c in args.tumor_classes.split(",") if c.strip()]
    alz_classes = [c.strip() for c in args.alz_classes.split(",") if c.strip()]

    # Build engine (same as GUI)
    engine = InferenceEngine(
        gatekeeper_path=args.gatekeeper_model,
        tumor_path=args.tumor_model,
        alz_path=args.alz_model,
    )

    # ---- Tumor evaluation ----
    tumor_paths, tumor_true = list_images_in_class_folders(args.tumor_val_root, tumor_classes)
    tumor_res = eval_with_engine(engine, tumor_paths, tumor_true, mode="tumor")
    tumor_cm = confusion_matrix(tumor_res.y_true, tumor_res.y_pred, labels=tumor_classes)

    save_confusion_matrix_png(
        tumor_cm, tumor_classes, "Tumor Confusion Matrix", os.path.join(out_dir, "tumor_confusion_matrix.png")
    )
    save_accuracy_bar_png(
        per_class_accuracy(tumor_res.y_true, tumor_res.y_pred, tumor_classes),
        "Tumor Per-Class Accuracy",
        os.path.join(out_dir, "tumor_accuracy_bar.png"),
    )

    # ---- Alzheimer evaluation ----
    alz_paths, alz_true = list_images_flat_with_csv(args.alz_val_root, args.alz_val_csv, alz_classes)
    alz_res = eval_with_engine(engine, alz_paths, alz_true, mode="alz")
    alz_cm = confusion_matrix(alz_res.y_true, alz_res.y_pred, labels=alz_classes)

    save_confusion_matrix_png(
        alz_cm, alz_classes, "Alzheimer Confusion Matrix", os.path.join(out_dir, "alz_confusion_matrix.png")
    )
    save_accuracy_bar_png(
        per_class_accuracy(alz_res.y_true, alz_res.y_pred, alz_classes),
        "Alzheimer Per-Class Accuracy",
        os.path.join(out_dir, "alz_accuracy_bar.png"),
    )

    # ---- Combined evaluation (tumor + alz into one label space) ----
    combined_true = []
    combined_pred = []
    combined_classes = [f"tumor:{c}" for c in tumor_classes] + [f"alz:{c}" for c in alz_classes]

    for t, p in zip(tumor_res.y_true, tumor_res.y_pred):
        combined_true.append(f"tumor:{t}")
        combined_pred.append(f"tumor:{p}")

    for t, p in zip(alz_res.y_true, alz_res.y_pred):
        combined_true.append(f"alz:{t}")
        combined_pred.append(f"alz:{p}")

    combined_cm = confusion_matrix(combined_true, combined_pred, labels=combined_classes)
    save_confusion_matrix_png(
        combined_cm, combined_classes, "Combined Confusion Matrix", os.path.join(out_dir, "combined_confusion_matrix.png")
    )
    save_accuracy_bar_png(
        per_class_accuracy(combined_true, combined_pred, combined_classes),
        "Combined Per-Class Accuracy",
        os.path.join(out_dir, "combined_accuracy_bar.png"),
    )

    # ---- Hierarchical evaluation (routing + specialist correctness) ----
    # Ground-truth route labels are derived from source dataset:
    #   tumor set => "tumor"
    #   alz set => "alzheimers"
    #   normal set => "normal" (optional)
    hier_paths = []
    hier_route_true = []

    hier_paths.extend(tumor_paths)
    hier_route_true.extend(["tumor"] * len(tumor_paths))

    hier_paths.extend(alz_paths)
    hier_route_true.extend(["alzheimers"] * len(alz_paths))

    # optional normal folder (flat)
    normal_paths = []
    if args.normal_val_root and os.path.isdir(args.normal_val_root):
        for r, _, files in os.walk(args.normal_val_root):
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    normal_paths.append(os.path.join(r, f))
        hier_paths.extend(normal_paths)
        hier_route_true.extend(["normal"] * len(normal_paths))

    # Evaluate routing
    hier_route_res = eval_with_engine(engine, hier_paths, hier_route_true, mode="route")

    # Hierarchical final correctness:
    # correct if (route correct) AND (specialist label correct when applicable)
    hier_final_true = []
    hier_final_pred = []
    hier_final_classes = ["normal"] + [f"tumor:{c}" for c in tumor_classes] + [f"alz:{c}" for c in alz_classes]

    correct_final = 0
    for pth, rt_true, rt_pred in zip(hier_paths, hier_route_true, hier_route_res.y_pred):
        res = engine.analyze(pth)

        if rt_true == "normal":
            hier_final_true.append("normal")
            hier_final_pred.append("normal" if rt_pred == "normal" else rt_pred)
            if rt_pred == "normal":
                correct_final += 1
            continue

        if rt_true == "tumor":
            true_label = "tumor:" + infer_true_label_from_tumor_path(pth, tumor_classes, args.tumor_val_root)
            hier_final_true.append(true_label)
            if res.route != "tumor" or res.final is None:
                hier_final_pred.append(res.route)
            else:
                hier_final_pred.append("tumor:" + res.final.label)
            if hier_final_pred[-1] == true_label and res.route == "tumor":
                correct_final += 1
            continue

        if rt_true == "alzheimers":
            true_label = "alz:" + infer_true_label_from_alz_csv(pth, args.alz_val_root, args.alz_val_csv, alz_classes)
            hier_final_true.append(true_label)
            if res.route != "alzheimers" or res.final is None:
                hier_final_pred.append(res.route)
            else:
                hier_final_pred.append("alz:" + res.final.label)
            if hier_final_pred[-1] == true_label and res.route == "alzheimers":
                correct_final += 1
            continue

    # Filter unknowns (if any inference failed)
    hier_final_cm = confusion_matrix(hier_final_true, hier_final_pred, labels=hier_final_classes)
    save_confusion_matrix_png(
        hier_final_cm, hier_final_classes, "Hierarchical Confusion Matrix", os.path.join(out_dir, "hierarchical_confusion_matrix.png")
    )
    save_accuracy_bar_png(
        per_class_accuracy(hier_final_true, hier_final_pred, hier_final_classes),
        "Hierarchical Per-Class Accuracy",
        os.path.join(out_dir, "hierarchical_accuracy_bar.png"),
    )

    routing_acc = accuracy_score(hier_route_res.y_true, hier_route_res.y_pred)
    overall_hier_acc = correct_final / max(1, len(hier_paths))

    # ---- Write metrics summary ----
    with open(os.path.join(out_dir, "metrics_summary.txt"), "w", encoding="utf-8") as f:
        write_metrics("Tumor", tumor_res.y_true, tumor_res.y_pred, tumor_classes, f)
        write_metrics("Alzheimer", alz_res.y_true, alz_res.y_pred, alz_classes, f)
        write_metrics("Combined", combined_true, combined_pred, combined_classes, f)

        f.write("\n=== Hierarchical (Gatekeeper → Specialist) ===\n")
        f.write(f"Routing accuracy (normal/tumor/alzheimers): {routing_acc:.4f}\n")
        f.write(f"Overall hierarchical accuracy (route + correct specialist label): {overall_hier_acc:.4f}\n\n")

        f.write("Routing classification report:\n")
        f.write(classification_report(hier_route_res.y_true, hier_route_res.y_pred, labels=sorted(set(hier_route_true)), zero_division=0))
        f.write("\n")

    print(f"[OK] Figures + metrics written to: {os.path.abspath(out_dir)}")


def infer_true_label_from_tumor_path(img_path: str, tumor_classes: List[str], tumor_root: str) -> str:
    # expects tumor_root/ClassName/...
    rel = os.path.relpath(img_path, tumor_root)
    top = rel.split(os.sep)[0]
    return top if top in tumor_classes else "notumor"


def infer_true_label_from_alz_csv(img_path: str, img_root: str, csv_path: str, alz_classes: List[str]) -> str:
    # lookup by filename in CSV
    import pandas as pd
    fn = os.path.relpath(img_path, img_root).replace("\\", "/")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "filename" not in df.columns:
        return alz_classes[0]
    row = df[df["filename"].astype(str) == os.path.basename(fn)]
    if row.empty:
        # try full relative path match
        row = df[df["filename"].astype(str) == fn]
    if row.empty:
        return alz_classes[0]

    r = row.iloc[0]
    best = None
    bestv = -1
    for c in alz_classes:
        if c in df.columns:
            v = float(r[c])
            if v > bestv:
                bestv = v
                best = c
    return best or alz_classes[0]


if __name__ == "__main__":
    main()
