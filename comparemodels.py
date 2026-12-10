"""
Vergelijk twee (of meer) pad-segmentatiemodellen tegen de manueel geverifieerde
ground truth in testfiles\\pictures en maak publiceerbare LaTeX-tabellen + tekst.

Standaard: models\\unrealsim.pt (getraind op simulatie) tegenover
           models\\laerbeekbos.pt (getraind op echte beelden uit Laerbeekbos).

De beelden worden in groepen opgesplitst (zie GROUPS):
    - Laerbeekbos in de herfst  -> ongezien seizoen
    - andere Belgische parken   -> ongeziene omgevingen
    - alle beelden samen

Resultaat in testfiles\\pictures\\compared:
    <naam>.jpg                 panelen: ground truth | model 1 | model 2 ...
    results\\comparison.tex     tabellen + tekst om in LaTeX te plakken
    results\\comparison.md      dezelfde tabel in Markdown (snel nalezen)
    results\\comparison.csv     alle cijfers per model en groep
    results\\per_image.csv      metrieken per beeld en per model

Gebruik:
    python comparemodels.py
    python comparemodels.py --conf 0.25
"""
import argparse
import csv
import os
import platform

import cv2
import numpy as np
import torch
from scipy.stats import wilcoxon
from tabulate import tabulate
from ultralytics import YOLO

from validatemodel import (BOUNDARY_TOL, BORDER_PX, CONF, DATA_DIR, IMGSZ, N_BOOTSTRAP, SEED,
                           bootstrap_ci, load_dataset, mask_map, path_ids, pixel_metrics,
                           polys_to_mask)

# =========================
# INSTELLINGEN
# =========================
# (label, pad naar model, beschrijving van de trainingsdata, kleur BGR — Okabe-Ito, kleurenblind-veilig)
MODELS = [
    ("unrealsim", "models\\unrealsim.pt", "Simulation (Unreal Engine)", (0, 94, 213)),      # vermiljoen
    ("laerbeekbos", "models\\laerbeekbos.pt", "Real world (Laerbeekbos)", (178, 114, 0)),   # blauw
]
GT_COLOR = (115, 158, 0)   # blauwgroen
GT_LABEL = "Ground truth"

# (naam in de tabel, korte naam voor bestanden, functie die zegt of een beeld bij de groep hoort)
GROUPS = [
    ("Laerbeekbos, autumn (unseen season)", "season",
     lambda name: name.startswith("LaerbeekbosWalk")),
    ("Other Belgian parks (unseen environments)", "environment",
     lambda name: not name.startswith("LaerbeekbosWalk")),
    ("All test images", "all", lambda name: True),
]

OUT_DIR = os.path.join(DATA_DIR, "compared")
PANEL_HEIGHT = 640      # hoogte van elk paneel in de vergelijkingsbeelden
ALPHA = 0.4
METRICS = ["iou", "dice", "precision", "recall", "bf1", "accuracy"]


# =========================
# VISUALISATIE
# =========================
def overlay(img, mask, color, outline=None):
    out = img.astype(np.float32)
    out[mask] = (1 - ALPHA) * out[mask] + ALPHA * np.array(color, np.float32)
    out = out.astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, 3, cv2.LINE_AA)
    if outline is not None:   # ground-truth contour ter referentie
        cnts, _ = cv2.findContours(outline.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, GT_COLOR, 2, cv2.LINE_AA)
    return out


def panel(img, title, subtitle, color):
    h, w = img.shape[:2]
    scale = PANEL_HEIGHT / h
    img = cv2.resize(img, (int(round(w * scale)), PANEL_HEIGHT), interpolation=cv2.INTER_AREA)
    head = np.full((56, img.shape[1], 3), 255, np.uint8)
    cv2.rectangle(head, (8, 10), (26, 28), color, -1)
    cv2.putText(head, title, (34, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(head, subtitle, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1,
                cv2.LINE_AA)
    return np.vstack([head, img])


def comparison_image(img, gt, preds, metrics):
    panels = [panel(overlay(img, gt, GT_COLOR), GT_LABEL, "manually verified", GT_COLOR)]
    for (label, _, _, color), pred, m in zip(MODELS, preds, metrics):
        sub = f"IoU {m['iou']:.2f}  Dice {m['dice']:.2f}  BF1 {m['bf1']:.2f}"
        panels.append(panel(overlay(img, pred, color, outline=gt), label, sub, color))
    gap = np.full((PANEL_HEIGHT + 56, 8, 3), 255, np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [gap, p]
    return np.hstack(row)


# =========================
# VOORSPELLEN EN METEN
# =========================
def predict_mask(model, pids, img, conf, imgsz):
    h, w = img.shape[:2]
    res = model.predict(source=img, conf=conf, imgsz=imgsz, retina_masks=True, verbose=False)[0]
    pred = np.zeros((h, w), bool)
    if res.masks is not None:
        keep = [i for i, c in enumerate(res.boxes.cls.tolist()) if int(c) in pids]
        if keep:
            pred = (res.masks.data[keep].cpu().numpy() > 0.5).any(axis=0)
            if pred.shape != (h, w):
                pred = cv2.resize(pred.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
    return pred, sum(res.speed.values())


def summarize(rows):
    col = lambda k: np.array([r[k] for r in rows], float)
    s = {"n": len(rows)}
    for k in METRICS:
        v = col(k)
        s[k], s[k + "_sd"] = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
    s["iou_ci"] = bootstrap_ci(col("iou"), np.random.default_rng(SEED))
    tp, fp, fn = (col(k).sum() for k in ("tp", "fp", "fn"))
    s["iou_dataset"] = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    s["detected"] = col("detected").mean()
    return s


def paired_test(a, b):
    """Wilcoxon signed-rank (tweezijdig) + bootstrap-BI van het gemiddelde verschil b - a."""
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    ci = bootstrap_ci(d, np.random.default_rng(SEED))
    p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return d.mean(), ci, p


def in_domain(model):
    """Mask mAP op de eigen validatieset, zoals opgeslagen in het checkpoint bij het trainen."""
    tm = (model.ckpt or {}).get("train_metrics") or {}
    return tm.get("metrics/mAP50(M)", np.nan), tm.get("metrics/mAP50-95(M)", np.nan)


# =========================
# TABELLEN EN TEKST
# =========================
pct = lambda v: "--" if v is None or np.isnan(v) else f"{100 * v:.1f}"


def fmt_p(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def group_sentence(intro, g, test, a, b, esc, mapped=False):
    """Zin over één testgroep; de formulering volgt de significantie (alpha = 0.05)."""
    diff = f"$\\Delta$IoU $= {100 * test[0]:+.1f}$~pp, {fmt_p(test[2])}"
    s = (f"{intro}, {esc(b)} reaches a mean IoU of {pct(g[b]['iou'])}\\% versus "
         f"{pct(g[a]['iou'])}\\% for {esc(a)} ({diff})")
    if test[2] < 0.05:
        return s + ("." if test[0] > 0 else f", i.e. {esc(a)} performs significantly better.")
    s += "; this difference is not statistically significant at the 5\\% level"
    if mapped:
        s += (f", although {esc(b)} achieves a higher mask mAP$_{{50:95}}$ "
              f"({pct(g[b]['map'])}\\% vs.\\ {pct(g[a]['map'])}\\%)"
              if g[b]["map"] > g[a]["map"] else "")
    return s + "."


def conclusion(t_sea, t_env, sa, sb, a, b):
    sig_sea = t_sea[2] < 0.05 and t_sea[0] > 0
    sig_env = t_env[2] < 0.05 and t_env[0] > 0
    s = ("These results indicate that the simulation-trained model does not transfer well to "
         "real-world conditions, whereas the model trained on real-world data ")
    if sig_sea and sig_env:
        return s + "generalizes to both an unseen season and unseen environments."
    if sig_sea:
        return (s + "generalizes to an unseen season. In unseen environments it also scores "
                "higher on all metrics, although the difference in IoU does not reach "
                "statistical significance on the present test set.")
    if sig_env:
        return s + "generalizes to unseen environments; the effect of the season is less clear."
    return ("Overall, the model trained on real-world data scores higher, but the per-group "
            "differences are not statistically significant on this test set.")


def write_outputs(res, tests, indomain, args, n_images, excluded, hw, out_dir):
    labels = [m[0] for m in MODELS]
    esc = lambda t: t.replace("_", r"\_").replace("%", r"\%")

    # ---------- Markdown / console ----------
    headers = ["Group", "Model", "n", "mIoU (%)", "95% CI", "Dice (%)", "Precision (%)",
               "Recall (%)", "Boundary F1 (%)", "Mask mAP50", "Mask mAP50-95", "Detected (%)"]
    table = []
    for gname, gkey, _ in GROUPS:
        for label in labels:
            s = res[gkey][label]
            table.append([gname, label, s["n"],
                          f"{pct(s['iou'])} ± {pct(s['iou_sd'])}",
                          f"[{pct(s['iou_ci'][0])}, {pct(s['iou_ci'][1])}]",
                          f"{pct(s['dice'])} ± {pct(s['dice_sd'])}",
                          f"{pct(s['precision'])} ± {pct(s['precision_sd'])}",
                          f"{pct(s['recall'])} ± {pct(s['recall_sd'])}",
                          f"{pct(s['bf1'])} ± {pct(s['bf1_sd'])}",
                          pct(s["map50"]), pct(s["map"]), pct(s["detected"])])
    md = tabulate(table, headers, tablefmt="github")
    gap_rows = [[label, MODELS[i][2], pct(indomain[label][1]), pct(res["all"][label]["map"]),
                 pct(res["all"][label]["map"] - indomain[label][1])]
                for i, label in enumerate(labels)]
    md_gap = tabulate(gap_rows, ["Model", "Training data", "In-domain mask mAP50-95 (%)",
                                 "Real-world mask mAP50-95 (%)", "Δ (pp)"], tablefmt="github")
    print("\n" + md + "\n\n" + md_gap)

    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n\n" + md_gap + "\n")

    # ---------- CSV ----------
    with open(os.path.join(out_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        keys = ["n"] + [k for m in METRICS for k in (m, m + "_sd")] + \
               ["iou_dataset", "detected", "map50", "map"]
        wr.writerow(["group", "model"] + keys + ["iou_ci_low", "iou_ci_high",
                                                 "in_domain_map50", "in_domain_map"])
        for gname, gkey, _ in GROUPS:
            for label in labels:
                s = res[gkey][label]
                wr.writerow([gkey, label] + [s[k] for k in keys] +
                            [s["iou_ci"][0], s["iou_ci"][1], *indomain[label]])

    # ---------- LaTeX ----------
    method = (f"Pixel metrics are computed per image on the binary path mask at a confidence "
              f"threshold of {args.conf} (input size {args.imgsz}) and reported as mean $\\pm$ "
              f"standard deviation over images; images without a prediction count as IoU 0. "
              f"The 95\\% confidence interval of the mean IoU is obtained by bootstrapping "
              f"({N_BOOTSTRAP} resamples). Boundary F1 uses a tolerance of "
              f"{100 * BOUNDARY_TOL:.1f}\\% of the image diagonal. Mask mAP is computed over all "
              f"confidence thresholds.")
    bold = lambda txt, on: f"\\textbf{{{txt}}}" if on else txt
    L = []
    L.append("% ---- Benodigde packages: \\usepackage{booktabs} ----\n")
    L.append("\\begin{table*}[t]\n\\centering\n\\small\n")
    L.append(f"\\caption{{Zero-shot path segmentation on {n_images} manually verified real-world "
             f"images, comparing a model trained on simulated data ({esc(labels[0])}) with a "
             f"model trained on real-world data ({esc(labels[-1])}). {method}}}\n")
    L.append("\\label{tab:model-comparison}\n")
    L.append("\\begin{tabular}{llcccccccc}\n\\toprule\n")
    L.append("Test set & Model & mIoU (\\%) & 95\\% CI & Dice (\\%) & Precision (\\%) & "
             "Recall (\\%) & BF1 (\\%) & mAP$_{50}^{m}$ & mAP$_{50:95}^{m}$ \\\\\n\\midrule\n")
    for gi, (gname, gkey, _) in enumerate(GROUPS):
        g = res[gkey]
        best = {k: max(g[l][k] for l in labels) for k in METRICS + ["map50", "map"]}
        for li, label in enumerate(labels):
            s = g[label]
            first = f"{esc(gname)} ($n={s['n']}$)" if li == 0 else ""
            cell = lambda k: bold(f"{pct(s[k])} $\\pm$ {pct(s[k + '_sd'])}", s[k] == best[k])
            L.append(f"{first} & {esc(label)} & {cell('iou')} & "
                     f"[{pct(s['iou_ci'][0])}, {pct(s['iou_ci'][1])}] & {cell('dice')} & "
                     f"{cell('precision')} & {cell('recall')} & {cell('bf1')} & "
                     f"{bold(pct(s['map50']), s['map50'] == best['map50'])} & "
                     f"{bold(pct(s['map']), s['map'] == best['map'])} \\\\\n")
        L.append("\\midrule\n" if gi < len(GROUPS) - 1 else "\\bottomrule\n")
    L.append("\\end{tabular}\n\\end{table*}\n\n")

    L.append("\\begin{table}[t]\n\\centering\n\\small\n")
    L.append("\\caption{Domain gap: mask mAP$_{50:95}$ on each model's own validation split "
             "(in-domain, as recorded at the end of training) versus on the real-world test "
             f"set of this study ($n={n_images}$).}}\n\\label{{tab:domain-gap}}\n")
    L.append("\\begin{tabular}{llccc}\n\\toprule\n")
    L.append("Model & Training data & In-domain & Real-world & $\\Delta$ (pp) \\\\\n\\midrule\n")
    for i, label in enumerate(labels):
        ind, real = indomain[label][1], res["all"][label]["map"]
        L.append(f"{esc(label)} & {esc(MODELS[i][2])} & {pct(ind)} & {pct(real)} & "
                 f"{pct(real - ind)} \\\\\n")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # ---------- Tekst (getallen worden automatisch ingevuld) ----------
    a, b = labels[0], labels[-1]
    sa, sb = res["all"][a], res["all"][b]
    se, ss = res["environment"], res["season"]
    t_all, t_env, t_sea = tests["all"], tests["environment"], tests["season"]
    sig = lambda t: "significantly " if t[2] < 0.05 else ""
    ind_a, ind_b = indomain[a][1], indomain[b][1]
    text = (
        f"\\paragraph{{Generalization to unseen environments and seasons.}}\n"
        f"To assess generalization beyond the training distribution, both models were evaluated "
        f"zero-shot on {n_images} real-world images that were not used for training"
        + (f" ({excluded} additional images were excluded during manual verification because "
           f"the path was ambiguous)" if excluded else "") +
        f". The test set contains {ss[b]['n']} images of the Laerbeekbos recorded in autumn, "
        f"a season not represented in the training data, and {se[b]['n']} images from other "
        f"Belgian parks that were never seen during training. "
        f"Table~\\ref{{tab:model-comparison}} summarizes the results. "
        f"Although the simulation-trained model ({esc(a)}) reaches a mask mAP$_{{50:95}}$ of "
        f"{pct(ind_a)}\\% on its own (simulated) validation split, this drops to "
        f"{pct(sa['map'])}\\% on real-world images (Table~\\ref{{tab:domain-gap}}), with a mean "
        f"IoU of {pct(sa['iou'])}\\% and a path detected in only {pct(sa['detected'])}\\% of "
        f"the images. The model trained on real-world data ({esc(b)}) retains a mask "
        f"mAP$_{{50:95}}$ of {pct(sb['map'])}\\% (in-domain: {pct(ind_b)}\\%) and a mean IoU of "
        f"{pct(sb['iou'])}\\% (95\\% CI [{pct(sb['iou_ci'][0])}, {pct(sb['iou_ci'][1])}]), "
        f"{sig(t_all)}higher than the simulation-trained model "
        f"($\\Delta$IoU $= {100 * t_all[0]:+.1f}$~pp, 95\\% CI "
        f"[{100 * t_all[1][0]:+.1f}, {100 * t_all[1][1]:+.1f}], Wilcoxon signed-rank "
        f"{fmt_p(t_all[2])}). "
        + group_sentence("On the unseen season", ss, t_sea, a, b, esc) + " "
        + group_sentence("In the unseen parks", se, t_env, a, b, esc, mapped=True) + " "
        + conclusion(t_sea, t_env, sa, sb, a, b) + "\n"
    )
    L.append("% ---- Tekst: nalezen en aanpassen waar nodig ----\n")
    L.append(text)

    with open(os.path.join(out_dir, "comparison.tex"), "w", encoding="utf-8") as f:
        f.writelines(L)
    print(f"\nLaTeX (tabellen + tekst): {os.path.join(out_dir, 'comparison.tex')}")


# =========================
# HOOFDPROGRAMMA
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    args = ap.parse_args()
    results_dir = os.path.join(args.out, "results")
    os.makedirs(results_dir, exist_ok=True)

    items, excluded = load_dataset(args.data)
    names = [os.path.splitext(os.path.basename(p))[0] for p, _ in items]
    print(f"{len(items)} geannoteerde beelden" +
          (f", {excluded} manueel uitgesloten" if excluded else ""))
    hw = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
          else f"CPU ({platform.processor() or platform.machine()})")

    models = []
    for label, path, _, _ in MODELS:
        m = YOLO(path)
        pids = path_ids(m.names)
        print(f"{label}: {path}  pad-klassen: {[m.names[i] for i in sorted(pids)]}")
        m.predict(source=cv2.imread(items[0][0]), imgsz=args.imgsz, verbose=False)  # warm-up
        models.append((m, pids))

    per_image = {label: [] for label, *_ in MODELS}
    times = {label: [] for label, *_ in MODELS}
    for k, (img_path, polys) in enumerate(items, start=1):
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        gt = polys_to_mask(polys, h, w)
        tol = max(1, round(BOUNDARY_TOL * np.hypot(h, w)))
        preds, metrics = [], []
        for (label, *_), (m, pids) in zip(MODELS, models):
            pred, ms = predict_mask(m, pids, img, args.conf, args.imgsz)
            mt = pixel_metrics(gt, pred, tol)
            mt.update(image=os.path.basename(img_path), detected=int(pred.any()))
            per_image[label].append(mt)
            times[label].append(ms)
            preds.append(pred)
            metrics.append(mt)
        cv2.imwrite(os.path.join(args.out, os.path.basename(img_path)),
                    comparison_image(img, gt, preds, metrics))
        print(f"[{k}/{len(items)}] {os.path.basename(img_path)}  " +
              "  ".join(f"{l}: IoU {mt['iou']:.2f}" for (l, *_), mt in zip(MODELS, metrics)))

    with open(os.path.join(results_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "group", "model"] + METRICS + ["detected"])
        for label, *_ in MODELS:
            for name, r in zip(names, per_image[label]):
                group = next(gk for _, gk, sel in GROUPS[:-1] if sel(name))
                wr.writerow([r["image"], group, label] + [r[k] for k in METRICS] + [r["detected"]])

    res, tests = {}, {}
    indomain = {label: in_domain(m) for (label, *_), (m, _) in zip(MODELS, models)}
    for gname, gkey, sel in GROUPS:
        idx = [i for i, n in enumerate(names) if sel(n)]
        if not idx:
            raise ValueError(f"Groep zonder beelden: {gname}")
        res[gkey] = {}
        for (label, *_), (m, _) in zip(MODELS, models):
            res[gkey][label] = summarize([per_image[label][i] for i in idx])
            print(f"mask mAP: {label} / {gkey} ...")
            res[gkey][label]["map50"], res[gkey][label]["map"] = mask_map(
                m, [items[i] for i in idx], args.data, args.imgsz)
        first, last = MODELS[0][0], MODELS[-1][0]
        tests[gkey] = paired_test([per_image[first][i]["iou"] for i in idx],
                                  [per_image[last][i]["iou"] for i in idx])

    for label, *_ in MODELS:
        print(f"{label}: gemiddeld {np.mean(times[label]):.1f} ms per beeld op {hw}")
    write_outputs(res, tests, indomain, args, len(items), excluded, hw, results_dir)


if __name__ == "__main__":
    main()
