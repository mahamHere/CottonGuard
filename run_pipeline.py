"""CottonGuard: full pipeline in one command.

    python run_pipeline.py --data "/path/SAR-CLD-2024/Original Dataset" \
                           --cross "/path/Cotton Leaf Disease Dataset with Severity Levels"

Steps: scan and clean data -> stratified split -> train MobileNetV3-Small and
EfficientNet-B0 -> test metrics -> cross-dataset test -> MC-dropout uncertainty ->
TFLite float32 / int8 export and CPU timing -> figures, metrics.json and the LaTeX
files used by the IEEE report (report/generated/).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cottonguard import data as D  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True, help="folder whose sub-folders are the classes")
    p.add_argument("--cross", default=None, help="second dataset for the cross-dataset test")
    p.add_argument("--out", default="results")
    p.add_argument("--report-dir", default="report/generated")
    p.add_argument("--backbones", nargs="+", default=["mobilenetv3small", "efficientnetb0"])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=10)
    p.add_argument("--epochs-ft", type=int, default=10)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--mc-T", type=int, default=30, help="Monte Carlo dropout passes")
    p.add_argument("--coverage", type=float, default=0.9,
                   help="share of validation images treated as 'confident'")
    p.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (testing only)")
    p.add_argument("--label-map", default=None,
                   help='optional JSON file {"folder name": "label"} to fix label names')
    p.add_argument("--min-class-count", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latency-images", type=int, default=50)
    return p.parse_args()


def class_weights(y, n):
    counts = np.bincount(y, minlength=n).astype(float)
    w = counts.sum() / (n * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(n)}


def metrics(y_true, y_pred, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "per_class_f1": [float(v) for v in f1_score(y_true, y_pred, average=None, labels=labels,
                                                    zero_division=0)],
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def load_images(paths, img_size):
    """Single images as float32 arrays (0-255), same preprocessing as training."""
    import tensorflow as tf
    out = []
    for p in paths:
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        img = tf.cast(tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), tf.float32)
        out.append(img.numpy())
    return out


def main():
    a = parse_args()
    import keras
    import tensorflow as tf
    from cottonguard import export as E
    from cottonguard import modeling as M
    from cottonguard import reporting as R
    from cottonguard import uncertainty as U

    keras.utils.set_random_seed(a.seed)
    out = Path(a.out)
    figs, arts = out / "figures", out / "artifacts"
    for d in (out, figs, arts):
        d.mkdir(parents=True, exist_ok=True)
    overrides = json.loads(Path(a.label_map).read_text()) if a.label_map else None
    weights = None if a.weights.lower() == "none" else a.weights

    # ------------------------------------------------------------ data
    print("\n[1/5] Scanning main dataset")
    df = D.scan_dataset(a.data, overrides)
    df, dstats = D.deduplicate(df)
    df = D.drop_rare_classes(df, a.min_class_count)
    df = D.stratified_split(df, seed=a.seed)
    classes = sorted(df.label.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    df["y"] = df.label.map(cidx)
    df.to_csv(out / "splits.csv", index=False)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    per_class = {c: {s: int(((df.label == c) & (df.split == s)).sum()) for s in ("train", "val", "test")}
                 for c in classes}
    print(f"  classes: {classes}\n  train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    cross = None
    if a.cross:
        print("\n[1b] Scanning cross-dataset")
        cdf = D.scan_dataset(a.cross, overrides)
        cdf, _ = D.deduplicate(cdf)
        overlap = cdf.md5.isin(set(df.md5))
        cdf = cdf[~overlap]
        shared = sorted(set(cdf.label) & set(classes))
        cdf = cdf[cdf.label.isin(shared)].reset_index(drop=True)
        print(f"  {int(overlap.sum())} files also in the main dataset removed; shared classes: {shared}")
        if len(shared) < 2 or cdf.empty:
            print("  WARNING: fewer than 2 shared classes; cross-dataset test skipped. "
                  "Check folder names or pass --label-map.")
        else:
            cdf["y"] = cdf.label.map(cidx)
            cdf.to_csv(out / "cross_images.csv", index=False)
            cross = {"n_images": int(len(cdf)), "shared_classes": shared,
                     "n_shared_classes": len(shared), "overlap_removed": int(overlap.sum()),
                     "per_class": cdf.label.value_counts().to_dict()}

    mk = lambda part, train=False: M.make_dataset(part.path, part.y, a.img_size, a.batch, train, a.seed)
    ds_tr, ds_va, ds_te = mk(tr, True), mk(va), mk(te)
    ds_cr = mk(cdf) if cross else None
    cw = class_weights(tr.y.values, len(classes))
    rep_imgs = np.stack(load_images(tr.sample(min(100, len(tr)), random_state=a.seed).path, a.img_size))
    test_imgs = load_images(te.path, a.img_size)

    results = {
        "settings": {k: v for k, v in vars(a).items()} | {"target_coverage": a.coverage,
                                                          "tensorflow": tf.__version__},
        "dataset": {"classes": classes, "n_images": int(len(df)), "n_classes": len(classes),
                    "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                    "per_class": per_class, **dstats},
        "cross": cross, "models": {},
    }
    curves = {}
    labels = list(range(len(classes)))

    for bb in a.backbones:
        name = M.BACKBONES[bb]
        print(f"\n[2/5] Training {name}")
        keras.utils.set_random_seed(a.seed)
        model, base = M.build_model(bb, len(classes), a.img_size, a.dropout, weights)
        hist = M.train_two_stage(model, base, ds_tr, ds_va, cw, a.epochs_head, a.epochs_ft)
        model.save(arts / f"{bb}.keras")

        print(f"[3/5] Evaluating {name}")
        r = {"display_name": name, "params_m": model.count_params() / 1e6,
             "train_minutes": hist["train_minutes"], "history": hist}
        fm = M.feature_model(model)
        W, b = M.head_weights(model)
        f_va, f_te = M.predict_features(fm, ds_va), M.predict_features(fm, ds_te)
        p_va, p_te = U.head_predict(f_va, W, b), U.head_predict(f_te, W, b)
        r["val"] = metrics(va.y.values, p_va.argmax(1), labels)
        r["test"] = metrics(te.y.values, p_te.argmax(1), labels)
        print(f"  test accuracy {r['test']['accuracy']:.3f}, macro F1 {r['test']['macro_f1']:.3f}")

        # MC dropout: threshold from validation, applied unchanged to test
        mp_va, ent_va = U.mc_dropout_predict(f_va, W, b, a.dropout, a.mc_T, seed=a.seed)
        mp_te, ent_te = U.mc_dropout_predict(f_te, W, b, a.dropout, a.mc_T, seed=a.seed + 1)
        thr = U.pick_threshold(ent_va, a.coverage)
        r["uncertainty"] = {"threshold_entropy": thr, "mc_test_accuracy":
                            float((mp_te.argmax(1) == te.y.values).mean()),
                            **U.selective_stats(te.y.values, mp_te.argmax(1), ent_te, thr)}
        curves[name] = U.coverage_curve(te.y.values, mp_te.argmax(1), ent_te)
        r["uncertainty"]["curve"] = {"coverage": curves[name][0], "accuracy": curves[name][1]}

        if cross:
            f_cr = M.predict_features(fm, ds_cr)
            p_cr = U.head_predict(f_cr, W, b)
            shared_idx = [cidx[c] for c in cross["shared_classes"]]
            restricted = np.array(shared_idx)[p_cr[:, shared_idx].argmax(1)]
            mc = metrics(cdf.y.values, p_cr.argmax(1), shared_idx)
            r["cross"] = {**mc, "accuracy_restricted": float((restricted == cdf.y.values).mean()),
                          "classes": cross["shared_classes"]}
            print(f"  cross-dataset accuracy {mc['accuracy']:.3f} (restricted "
                  f"{r['cross']['accuracy_restricted']:.3f}), macro F1 {mc['macro_f1']:.3f}")

        print(f"[4/5] TFLite export {name}")
        f32 = E.export_tflite(fm, arts / f"{bb}_features_float32.tflite")
        i8 = E.export_tflite(fm, arts / f"{bb}_features_int8.tflite", rep_imgs)
        np.savez(arts / f"{bb}_head.npz", W=W, b=b)
        run32, run8 = E.TFLiteFeatures(f32), E.TFLiteFeatures(i8)
        head_mb = os.path.getsize(arts / f"{bb}_head.npz") / 2**20
        f8 = np.stack([run8(img) for img in test_imgs])
        r["tflite"] = {
            "float_mb": E.file_mb(f32) + head_mb, "int8_mb": E.file_mb(i8) + head_mb,
            "float_ms": E.benchmark_latency(run32, test_imgs, n=a.latency_images),
            "int8_ms": E.benchmark_latency(run8, test_imgs, n=a.latency_images),
            "int8_test_accuracy": float((U.head_predict(f8, W, b).argmax(1) == te.y.values).mean()),
            "timing_note": "single CPU thread on the machine that ran this script (not a phone)",
        }
        print(f"  int8 {r['tflite']['int8_mb']:.1f} MB, {r['tflite']['int8_ms']:.1f} ms/image, "
              f"test acc {r['tflite']['int8_test_accuracy']:.3f}")
        (arts / f"{bb}_config.json").write_text(json.dumps({
            "classes": classes, "img_size": a.img_size, "dropout": a.dropout, "mc_T": a.mc_T,
            "entropy_threshold": thr, "backbone": bb}, indent=2))
        results["models"][bb] = r
        keras.backend.clear_session()

    # ------------------------------------------------------------ outputs
    print("\n[5/5] Writing figures, metrics.json and report files")
    best = max(results["models"], key=lambda k: results["models"][k]["val"]["macro_f1"])
    results["best_model"] = best  # chosen on validation, never on test
    bm = results["models"][best]
    R.plot_confusion(np.array(bm["test"]["confusion"]), classes, figs / "confusion_test.png",
                     f"{bm['display_name']}, test set")
    R.plot_coverage(curves, figs / "coverage_curve.png")
    if cross:
        sidx = [cidx[c] for c in cross["shared_classes"]]
        R.plot_confusion(np.array(bm["cross"]["confusion"]), cross["shared_classes"],
                         figs / "confusion_cross.png", f"{bm['display_name']}, second dataset")
    R.save_json(results, out / "metrics.json")
    R.write_latex(results, a.report_dir)
    for fig in ("confusion_test.png", "coverage_curve.png", "confusion_cross.png"):
        if (figs / fig).exists():
            Path(a.report_dir, fig).write_bytes((figs / fig).read_bytes())
    print(f"Done. Best model on validation: {bm['display_name']}. See {out}/metrics.json")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Total time {(time.time() - t0) / 60:.1f} min")
