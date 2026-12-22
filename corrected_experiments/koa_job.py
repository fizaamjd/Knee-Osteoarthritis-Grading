"""KL grading experiments, one job per process.

usage: python -u koa_job.py <job> [model]
jobs:  train <ResNet50|InceptionResNetV2|Xception|DenseNet201>
       scratch        Xception from random initialisation
       imagesplit     Xception on an image-level random split (leakage experiment)
       evaluate       metrics with bootstrap CIs, figures, explanation figure
       xaichecks      Grad-CAM randomisation test, deletion/insertion for Grad-CAM/LIME/SHAP
Every output is written to OUT (Google Drive) so finished work survives a disconnect.
"""
import os, sys, json, time, zipfile, glob, hashlib, collections, random
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
OUT = os.environ.get("KOA_OUT", "/content/drive/MyDrive/koa_results")
os.makedirs(OUT, exist_ok=True)
DATA = "/content/koa_clean"
IMG, BS, NC = 224, 32, 5
FP32_MODELS = {"InceptionResNetV2"}
JOB = sys.argv[1]
print(f"=== job {' '.join(sys.argv[1:])} | TF {tf.__version__} | GPU {tf.config.list_physical_devices('GPU')}", flush=True)

# ---------------- data ----------------
DRIVE_ZIP = os.path.join(os.path.dirname(OUT), "koa_data", "koa_clean.zip")  # kept in Drive for later runtimes
if not os.path.isdir(DATA):
    z = DRIVE_ZIP
    if not os.path.exists(z):
        z = "/content/koa_clean.zip"
        with open(z, "wb") as w:
            for p in sorted(glob.glob("/content/part_a?")): w.write(open(p, "rb").read())
    sha = hashlib.sha256(open(z, "rb").read()).hexdigest()
    assert sha == "ab7df242c5a734a4d6595a05f13602863088a3b21e4c5c0561def61b650d46bc", "dataset upload incomplete"
    zipfile.ZipFile(z).extractall("/content")
    if not os.path.exists(DRIVE_ZIP):
        import shutil; os.makedirs(os.path.dirname(DRIVE_ZIP), exist_ok=True); shutil.copy(z, DRIVE_ZIP)

rows = [{"path": f"{DATA}/{g}/{f}", "file": f, "patient": f[:-5], "kl": int(g)}
        for g in "01234" for f in sorted(os.listdir(f"{DATA}/{g}"))]
df = pd.DataFrame(rows)
assert df.file.is_unique and len(df) == 5946

# participant-level split 70/15/15 (deterministic)
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
rest_idx, test_idx = next(sgkf.split(df, df.kl, df.patient))
rest = df.iloc[rest_idx].reset_index(drop=True)
tr_idx, va_idx = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED).split(rest, rest.kl, rest.patient))
df["split"] = "train"
df.loc[df.file.isin(rest.iloc[va_idx].file), "split"] = "val"
df.loc[df.file.isin(df.iloc[test_idx].file), "split"] = "test"
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(df[df.split == a].patient) & set(df[df.split == b].patient)
TRN, VAL, TST = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
if not os.path.exists(f"{OUT}/split.csv"):
    df.to_csv(f"{OUT}/split.csv", index=False)
    t = pd.crosstab(df.kl, df.split)[["train", "val", "test"]]; t.loc["total"] = t.sum(); t.to_csv(f"{OUT}/split_table.csv")

# image-level split with identical set sizes (leakage experiment)
r_i, te_i = train_test_split(np.arange(len(df)), test_size=len(TST), stratify=df.kl, random_state=SEED)
tr_i, va_i = train_test_split(r_i, test_size=len(VAL), stratify=df.kl.values[r_i], random_state=SEED)
ITRN, IVAL, ITST = (df.iloc[i].reset_index(drop=True) for i in (tr_i, va_i, te_i))

# ---------------- pipeline ----------------
A = tf.keras.applications
ARCH = {"ResNet50": (A.ResNet50, A.resnet50.preprocess_input),
        "InceptionResNetV2": (A.InceptionResNetV2, A.inception_resnet_v2.preprocess_input),
        "Xception": (A.Xception, A.xception.preprocess_input),
        "DenseNet201": (A.DenseNet201, A.densenet.preprocess_input)}

def load(path):
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (IMG, IMG))  # float 0..255

def make_augment():
    L = tf.keras.layers
    return tf.keras.Sequential([L.RandomFlip("horizontal", dtype="float32"), L.RandomRotation(0.04, dtype="float32"),
                                L.RandomTranslation(0.05, 0.05, dtype="float32"), L.RandomZoom(0.1, dtype="float32"),
                                L.RandomContrast(0.15, dtype="float32"),
                                L.RandomBrightness(0.1, value_range=(0, 255), dtype="float32")], name="augment")

def make_ds(frame, preprocess, training, augment=None):
    ds = tf.data.Dataset.from_tensor_slices((frame.path.values, tf.one_hot(frame.kl.values, NC)))
    ds = ds.map(lambda p, y: (tf.cast(tf.round(load(p)), tf.uint8), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training: ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BS).map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training: ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess(tf.clip_by_value(x, 0, 255)), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

def build(name, weights):
    fn, _ = ARCH[name]
    inp = tf.keras.Input((IMG, IMG, 3))
    base = fn(include_top=False, weights=weights, input_tensor=inp)
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(NC, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inp, out, name=name), base

def cbs(patience):
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7)]

def train(name, tag, trn, val, tst, pretrained=True):
    if os.path.exists(f"{OUT}/{tag}_test_probs.npy"):
        print("already done:", tag); return
    # InceptionResNetV2 collapsed to a constant prediction under mixed_float16 when fine-tuning began,
    # so it is trained in float32; the other networks use mixed precision.
    tf.keras.mixed_precision.set_global_policy("float32" if name in FP32_MODELS else "mixed_float16")
    _, prep = ARCH[name]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(NC), y=trn.kl)))
    print("class weights", {k: round(v, 4) for k, v in cw.items()}, flush=True)
    aug = make_augment()
    ds_tr, ds_va = make_ds(trn, prep, True, aug), make_ds(val, prep, False)
    model, base = build(name, "imagenet" if pretrained else None)
    hist = collections.defaultdict(list); t0 = time.time()
    if pretrained:
        base.trainable = False
        model.compile(tf.keras.optimizers.Adam(1e-3), "categorical_crossentropy", metrics=["accuracy"])
        h = model.fit(ds_tr, validation_data=ds_va, epochs=5, class_weight=cw, verbose=2)
        for k, v in h.history.items(): hist[k] += [float(x) for x in v]
        base.trainable = True
        for l in base.layers:
            if isinstance(l, tf.keras.layers.BatchNormalization): l.trainable = False
        model.compile(tf.keras.optimizers.Adam(1e-4), "categorical_crossentropy", metrics=["accuracy"])
        h = model.fit(ds_tr, validation_data=ds_va, epochs=35, class_weight=cw, callbacks=cbs(7), verbose=2)
    else:
        model.compile(tf.keras.optimizers.Adam(1e-3), "categorical_crossentropy", metrics=["accuracy"])
        h = model.fit(ds_tr, validation_data=ds_va, epochs=50, class_weight=cw, callbacks=cbs(8), verbose=2)
    for k, v in h.history.items(): hist[k] += [float(x) for x in v]
    mins = (time.time() - t0) / 60
    model.save(f"{OUT}/{tag}.keras")
    np.save(f"{OUT}/{tag}_val_probs.npy", model.predict(ds_va, verbose=0))
    np.save(f"{OUT}/{tag}_test_probs.npy", model.predict(make_ds(tst, prep, False), verbose=0))  # single test pass
    json.dump({"history": dict(hist), "train_minutes": mins, "epochs": len(hist["loss"]),
               "params": int(model.count_params()), "class_weight": {str(k): float(v) for k, v in cw.items()}},
              open(f"{OUT}/{tag}_train.json", "w"))
    print(f"DONE {tag}: {len(hist['loss'])} epochs, {mins:.1f} min", flush=True)

# ---------------- metrics ----------------
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_fscore_support, mean_absolute_error)

def boot_index(frame, n=1000):
    groups = collections.defaultdict(list)
    for i, p in enumerate(frame.patient.values): groups[p].append(i)
    keys = list(groups); rng = np.random.default_rng(SEED)
    return [np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(n)]

def metrics(yt, yp, pr):
    return {"accuracy": accuracy_score(yt, yp), "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro"), "qwk": cohen_kappa_score(yt, yp, weights="quadratic"),
            "mae": mean_absolute_error(yt, yp), "macro_auc": roc_auc_score(yt, pr, multi_class="ovr", average="macro")}

def evaluate(frame, probs, boot):
    y = frame.kl.values; yp = probs.argmax(1)
    point = metrics(y, yp, probs); bs = collections.defaultdict(list)
    for idx in boot:
        if len(np.unique(y[idx])) < NC: continue
        for k, v in metrics(y[idx], yp[idx], probs[idx]).items(): bs[k].append(v)
    res = {k: {"value": round(float(v), 4), "ci95": [round(float(np.percentile(bs[k], 2.5)), 4),
                                                      round(float(np.percentile(bs[k], 97.5)), 4)]} for k, v in point.items()}
    p, r, f, s = precision_recall_fscore_support(y, yp, labels=range(NC), zero_division=0)
    res["per_class"] = {str(c): {"precision": round(float(p[c]), 3), "recall": round(float(r[c]), 3),
                                 "f1": round(float(f[c]), 3), "support": int(s[c])} for c in range(NC)}
    res["confusion"] = confusion_matrix(y, yp, labels=range(NC)).tolist()
    return res

def gradcam_fn(m, prep):
    lc = [l for l in m.layers if len(l.output.shape) == 4][-1].name
    gm = tf.keras.Model(m.inputs, [m.get_layer(lc).output, m.output])
    def cam(img, cls):
        with tf.GradientTape() as tape:
            conv, pred = gm(prep(img[None].copy())); score = pred[:, cls]
        g = tape.gradient(score, conv)
        w = tf.reduce_mean(tf.cast(g, tf.float32), axis=(0, 1, 2))
        c = tf.nn.relu(tf.reduce_sum(tf.cast(conv[0], tf.float32) * w, -1)).numpy()
        c = tf.image.resize(c[..., None], (IMG, IMG)).numpy()[..., 0]
        return c / (c.max() + 1e-8)
    return cam

def load_trained(tag):
    """Load a saved model. Without a GPU, rebuild it in float32 (CPU float16 kernels are slow or missing)."""
    name = tag.split("_")[0]
    if tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("float32" if name in FP32_MODELS else "mixed_float16")
        return tf.keras.models.load_model(f"{OUT}/{tag}.keras")
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if name not in FP32_MODELS else "float32")
    w = tf.keras.models.load_model(f"{OUT}/{tag}.keras").get_weights()
    tf.keras.backend.clear_session(); tf.keras.mixed_precision.set_global_policy("float32")
    m, _ = build(name, None); m.set_weights(w); return m

def best_model():
    def vq(t): return cohen_kappa_score(VAL.kl.values, np.load(f"{OUT}/{t}_val_probs.npy").argmax(1), weights="quadratic")
    vals = {t: round(float(vq(t)), 4) for t in ARCH}
    return max(vals, key=vals.get), vals

# ---------------- jobs ----------------
if JOB == "train":
    train(sys.argv[2], sys.argv[2], TRN, VAL, TST, pretrained=True)

elif JOB == "scratch":
    train("Xception", "Xception_scratch", TRN, VAL, TST, pretrained=False)

elif JOB == "imagesplit":
    train("Xception", "Xception_imagesplit", ITRN, IVAL, ITST, pretrained=True)
    shared = set(ITST.patient) & (set(ITRN.patient) | set(IVAL.patient))
    p = np.load(f"{OUT}/Xception_imagesplit_test_probs.npy")
    mask = ITST.patient.isin(shared).values; y = ITST.kl.values
    json.dump({"test_images": len(ITST), "test_patients": int(ITST.patient.nunique()),
               "test_images_with_patient_in_train_or_val": int(mask.sum()), "test_patients_shared": len(shared),
               "metrics": evaluate(ITST, p, boot_index(ITST)),
               "acc_shared": float((p[mask].argmax(1) == y[mask]).mean()),
               "acc_unshared": float((p[~mask].argmax(1) == y[~mask]).mean()), "n_unshared": int((~mask).sum())},
              open(f"{OUT}/leakage_experiment.json", "w"), indent=1)
    print("DONE imagesplit evaluation", flush=True)

elif JOB == "evaluate":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
    tags = [t for t in list(ARCH) + ["Xception_scratch"] if os.path.exists(f"{OUT}/{t}_test_probs.npy")]
    probs = {t: np.load(f"{OUT}/{t}_test_probs.npy") for t in tags}
    members = [t for t in ARCH if t in probs]
    probs["Ensemble"] = np.mean([probs[t] for t in members], axis=0)
    boot = boot_index(TST); y = TST.kl.values
    R = {t: evaluate(TST, p, boot) for t, p in probs.items()}
    for t in R:
        if os.path.exists(f"{OUT}/{t}_train.json"):
            j = json.load(open(f"{OUT}/{t}_train.json")); R[t].update(epochs=j["epochs"], train_minutes=round(j["train_minutes"], 1), params=j["params"])
    best, vq = best_model(); R["_meta"] = {"best_by_val_qwk": best, "val_qwk": vq, "ensemble_members": members}
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
    names = [f"KL{c}" for c in range(NC)]; show = [t for t in probs]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for ax, t in zip(axs.ravel(), show):
        cm = np.array(R[t]["confusion"]); sns.heatmap(cm / cm.sum(1, keepdims=True), annot=cm, fmt="d", cmap="Blues",
                    cbar=False, ax=ax, xticklabels=names, yticklabels=names, vmin=0, vmax=1)
        ax.set_title(t.replace("_scratch", " (from scratch)")); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axs.ravel()[len(show):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_confusion.png", dpi=200); plt.close()
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for ax, t in zip(axs.ravel(), show):
        for c in range(NC):
            fpr, tpr, _ = roc_curve(y == c, probs[t][:, c]); ax.plot(fpr, tpr, lw=1.3, label=f"KL{c} (AUC {roc_auc_score(y == c, probs[t][:, c]):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=.7); ax.set_title(t.replace("_scratch", " (from scratch)"))
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=7, loc="lower right")
    for ax in axs.ravel()[len(show):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_roc.png", dpi=200); plt.close()
    ht = [t for t in tags]
    fig, axs = plt.subplots(2, len(ht), figsize=(3.6 * len(ht), 6), squeeze=False)
    for i, t in enumerate(ht):
        h = json.load(open(f"{OUT}/{t}_train.json"))["history"]
        axs[0, i].plot(h["accuracy"], label="train"); axs[0, i].plot(h["val_accuracy"], label="validation")
        axs[1, i].plot(h["loss"], label="train"); axs[1, i].plot(h["val_loss"], label="validation")
        if "scratch" not in t:
            for a in axs[:, i]: a.axvline(4.5, color="grey", ls=":", lw=.8)
        axs[0, i].set_title(t.replace("_scratch", "\n(from scratch)"), fontsize=10); axs[1, i].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Accuracy"); axs[1, 0].set_ylabel("Loss"); axs[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_curves.png", dpi=200); plt.close()
    # explanation figure for the best model (chosen on validation)
    from lime import lime_image; from skimage.segmentation import mark_boundaries; import shap
    model = load_trained(best); prep = ARCH[best][1]
    pr = lambda b: model.predict(prep(np.array(b, dtype=np.float32)), verbose=0, batch_size=64)
    pb = probs[best]; picks = []
    for c in range(NC):
        idx = np.where((y == c) & (pb.argmax(1) == c))[0]
        picks.append(int(idx[np.argmax(pb[idx, c])]) if len(idx) else int(np.where(y == c)[0][0]))
    imgs = np.stack([load(TST.path[i]).numpy() for i in picks]); cam = gradcam_fn(model, prep)
    lexp = lime_image.LimeImageExplainer(random_state=SEED)
    sexp = shap.Explainer(pr, shap.maskers.Image("blur(32,32)", (IMG, IMG, 3)))
    fig, axs = plt.subplots(NC, 4, figsize=(11, 2.9 * NC))
    for r, (i, im) in enumerate(zip(picks, imgs)):
        c = int(pb[i].argmax())
        axs[r, 0].imshow(im.astype("uint8")); axs[r, 0].set_title(f"True KL{y[i]}, predicted KL{c} ({pb[i, c]:.2f})", fontsize=9)
        axs[r, 1].imshow(im.astype("uint8")); axs[r, 1].imshow(cam(im, c), cmap="jet", alpha=.4); axs[r, 1].set_title("Grad-CAM", fontsize=9)
        e = lexp.explain_instance(im.astype("double"), pr, labels=(c,), top_labels=None, num_samples=1000, random_seed=SEED)
        tmp, mask = e.get_image_and_mask(c, positive_only=True, num_features=5, hide_rest=False)
        axs[r, 2].imshow(mark_boundaries(tmp / 255.0, mask)); axs[r, 2].set_title("LIME", fontsize=9)
        sv = sexp(im[None], max_evals=1000, batch_size=64, outputs=[c]).values[0][..., 0].sum(-1); lim = np.abs(sv).max() + 1e-12
        axs[r, 3].imshow(im.astype("uint8").mean(-1), cmap="gray"); axs[r, 3].imshow(sv, cmap="bwr", vmin=-lim, vmax=lim, alpha=.55)
        axs[r, 3].set_title("SHAP", fontsize=9)
        for a in axs[r]: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_xai.png", dpi=170); plt.close()
    json.dump({"best_model": best, "val_qwk": vq, "picks": picks, "pick_files": TST.file[picks].tolist()},
              open(f"{OUT}/xai.json", "w"), indent=1)
    print("DONE evaluate", json.dumps({t: {k: R[t][k]["value"] for k in ["accuracy", "balanced_accuracy", "qwk", "mae"]} for t in probs}), flush=True)

elif JOB == "xaichecks":
    from scipy.stats import spearmanr
    from lime import lime_image; import shap
    trapz = getattr(np, "trapezoid", None) or np.trapz
    best, _ = best_model(); prep = ARCH[best][1]
    model = load_trained(best)
    pr = lambda b, m=model: m.predict(prep(np.array(b, dtype=np.float32)), verbose=0, batch_size=64)
    rng = np.random.default_rng(SEED); idx = rng.choice(len(TST), 100, replace=False)
    imgs = np.stack([load(TST.path[i]).numpy() for i in idx]); pc = pr(imgs).argmax(1)
    cam = gradcam_fn(model, prep); maps = [cam(im, c) for im, c in zip(imgs, pc)]
    weighted = [l for l in model.layers if l.get_weights()]
    sanity = {}
    for stage, k in {"head": 1, "top_quarter": max(1, len(weighted) // 4), "all": len(weighted)}.items():
        rm = tf.keras.models.clone_model(model); rm.set_weights(model.get_weights())
        g = np.random.default_rng(SEED)
        for l in [l for l in rm.layers if l.get_weights()][-k:]:
            l.set_weights([g.normal(0, 0.05, w.shape).astype(w.dtype) if w.ndim > 1 else w for w in l.get_weights()])
        rc = gradcam_fn(rm, prep); rh = []
        for im, c, mt in zip(imgs, pc, maps):
            v = spearmanr(mt.ravel(), rc(im, c).ravel()).correlation; rh.append(0.0 if np.isnan(v) else float(v))
        sanity[stage] = {"layers": k, "rho_mean": float(np.mean(rh)), "rho_sd": float(np.std(rh))}
        print("sanity", stage, sanity[stage], flush=True); del rm
    blur = lambda im: tf.image.resize(tf.image.resize(im[None], (14, 14)), (IMG, IMG)).numpy()[0]
    lexp = lime_image.LimeImageExplainer(random_state=SEED)
    sexp = shap.Explainer(pr, shap.maskers.Image("blur(32,32)", (IMG, IMG, 3)))
    def lime_map(im, c):
        e = lexp.explain_instance(im.astype("double"), pr, labels=(c,), top_labels=None, num_samples=1000, random_seed=SEED)
        m = np.zeros(e.segments.shape, np.float32)
        for s, w in e.local_exp[c]: m[e.segments == s] = w
        return m
    def del_ins(im, c, sal, steps=20):
        order = np.argsort(-sal.ravel(), kind="stable"); base = blur(im); n = order.size; D, I = [], []
        for s in range(steps + 1):
            msk = np.zeros(n, bool); msk[order[:int(n * s / steps)]] = True; msk = msk.reshape(IMG, IMG)[..., None]
            D.append(np.where(msk, base, im)); I.append(np.where(msk, im, base))
        x = np.linspace(0, 1, steps + 1)
        return float(trapz(pr(np.stack(D))[:, c], x)), float(trapz(pr(np.stack(I))[:, c], x))
    F = collections.defaultdict(lambda: {"deletion": [], "insertion": []})
    for j in range(50):
        im, c = imgs[j], int(pc[j])
        sal = {"Grad-CAM": maps[j], "LIME": lime_map(im, c),
               "SHAP": sexp(im[None], max_evals=1000, batch_size=64, outputs=[c]).values[0][..., 0].sum(-1),
               "Random": np.random.default_rng(SEED + j).random((IMG, IMG))}
        for mth, s in sal.items():
            d, i_ = del_ins(im, c, s); F[mth]["deletion"].append(d); F[mth]["insertion"].append(i_)
        if j % 10 == 9:
            print("faithfulness", j + 1, "/ 50", flush=True)
            json.dump({"done": j + 1, "sanity": sanity, "raw": {m: d for m, d in F.items()}}, open(f"{OUT}/xai_checks_partial.json", "w"))
    summ = {m: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in d.items()} for m, d in F.items()}
    json.dump({"best_model": best, "n_sanity": 100, "n_faithfulness": 50, "sanity": sanity, "deletion_insertion": summ,
               "raw": {m: d for m, d in F.items()}}, open(f"{OUT}/xai_checks.json", "w"), indent=1)
    print("DONE xaichecks", json.dumps(summ), flush=True)
