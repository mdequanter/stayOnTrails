"""
Valideer een of meer YOLO-segmentatiemodellen tegen manueel geverifieerde
ground-truth annotaties (YOLO-segmentatieformaat) en maak een publiceerbare tabel.

Ground truth : testfiles\\pictures\\*.jpg + *.txt (+ classes.txt)
Visualisatie : testfiles\\pictures\\validated\\*.jpg
               groen   = ground truth
               magenta = voorspelling van het model
Resultaten   : testfiles\\pictures\\validated\\results\\
               summary.csv, summary.md, summary.tex, per_image_<model>.csv

Metrieken (klasse "pad", binaire segmentatie per beeld):
  IoU (Jaccard), Dice (F1), precision, recall, pixel accuracy,
  Boundary F1 (contour F-maat met tolerantie 0.8% van de beelddiagonaal, zoals DAVIS),
  gemiddelde +- standaardafwijking over de beelden, 95% bootstrap-BI voor IoU en Dice,
  dataset-IoU (alle pixels samen), en instance-niveau mask mAP50 / mAP50-95 (Ultralytics).

Gebruik:
    python validatemodel.py
    python validatemodel.py --model models\\laerbeekbos.pt models\\kaai.pt models\\denham.pt
    python validatemodel.py --conf 0.25
"""
import argparse
import csv
import os
import platform
import shutil
import tempfile

import cv2
import numpy as np
import torch
from tabulate import tabulate
from ultralytics import YOLO

# =========================
# INSTELLINGEN
# =========================
MODELS = ["models\\laerbeekbos.pt"]
DATA_DIR = "testfiles\\pictures"
OUT_DIR = os.path.join(DATA_DIR, "validated")
CONF = 0.5              # drempel voor de pixelmetrieken (mAP gebruikt alle drempels)
IMGSZ = 640
BOUNDARY_TOL = 0.008    # tolerantie Boundary F1 als fractie van de beelddiagonaal
BORDER_PX = 5           # contourpixels zo dicht bij de beeldrand tellen niet (afsnijding door het kader)
N_BOOTSTRAP = 10000
SEED = 0
ALPHA = 0.35
REVIEW_FILE = "review.csv"    # beslissingen uit annotateimages.py
GT_COLOR = (0, 200, 0)        # BGR groen
PRED_COLOR = (255, 0, 255)    # BGR magenta


def path_ids(names):
    """Klasse-id's die als pad tellen (naam bevat 'path'); geen zo'n klasse = alle klassen."""
    ids = {i for i, n in names.items() if "path" in n.lower()}
    return ids or set(names)


# =========================
# GROUND TRUTH
# =========================
def load_review(data_dir):
    """Beslissingen uit annotateimages.py: {beeldnaam zonder extensie: confirmed/ignored}."""
    path = os.path.join(data_dir, REVIEW_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return {os.path.splitext(r["image"])[0]: r["decision"] for r in csv.DictReader(f)}


def load_dataset(data_dir):
    """Geeft (lijst van (beeldpad, polygonen), aantal manueel uitgesloten beelden).

    Is er een review.csv, dan tellen alleen de bevestigde beelden mee; manueel
    genegeerde beelden (pad onduidelijk) worden uitgesloten, ook als hun bestanden
    nog in de map staan. Beelden zonder detectie door het geteste model tellen wel mee.
    """
    with open(os.path.join(data_dir, "classes.txt")) as f:
        gt_names = {i: n.strip() for i, n in enumerate(f) if n.strip()}
    gt_path_ids = path_ids(gt_names)
    review = load_review(data_dir)
    excluded = sum(d == "ignored" for d in review.values()) if review else 0
    items = []
    for fn in sorted(os.listdir(data_dir)):
        if not fn.lower().endswith(".jpg"):
            continue
        if review is not None and review.get(os.path.splitext(fn)[0]) != "confirmed":
            print(f"Uitgesloten (niet bevestigd in {REVIEW_FILE}): {fn}")
            continue
        txt = os.path.join(data_dir, os.path.splitext(fn)[0] + ".txt")
        if not os.path.isfile(txt):
            print(f"Overgeslagen (geen annotatie): {fn}")
            continue
        polys = []
        with open(txt) as f:
            for line in f:
                v = line.split()
                if len(v) >= 7 and int(v[0]) in gt_path_ids:
                    polys.append(np.array(v[1:], dtype=np.float64).reshape(-1, 2))
        items.append((os.path.join(data_dir, fn), polys))
    if not items:
        raise FileNotFoundError(f"Geen geannoteerde beelden gevonden in {data_dir}")
    if review is not None:
        missing = [n for n, d in review.items() if d == "confirmed"
                   and n not in {os.path.splitext(os.path.basename(p))[0] for p, _ in items}]
        for n in missing:
            print(f"Let op: bevestigd in {REVIEW_FILE} maar beeld of annotatie ontbreekt: {n}")
    return items, excluded


def polys_to_mask(polys, h, w):
    mask = np.zeros((h, w), np.uint8)
    pts = [np.round(p * (w, h)).astype(np.int32).reshape(-1, 1, 2) for p in polys]
    if pts:
        cv2.fillPoly(mask, pts, 1)
    return mask.astype(bool)


# =========================
# METRIEKEN
# =========================
def boundary(mask):
    """Contour van het masker; de afsnijding door de beeldrand is geen padrand en telt niet."""
    m = mask.astype(np.uint8)
    b = (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
    b[:BORDER_PX, :] = b[-BORDER_PX:, :] = b[:, :BORDER_PX] = b[:, -BORDER_PX:] = False
    return b


def boundary_f1(gt, pred, tol_px):
    gb, pb = boundary(gt), boundary(pred)
    if not gb.any() and not pb.any():
        return 1.0
    if not gb.any() or not pb.any():
        return 0.0
    dist_to_gt = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform((~pb).astype(np.uint8), cv2.DIST_L2, 3)
    p = float((dist_to_gt[pb] <= tol_px).mean())
    r = float((dist_to_pred[gb] <= tol_px).mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def pixel_metrics(gt, pred, tol_px):
    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())
    tn = int(gt.size - tp - fp - fn)
    safe = lambda a, b, empty: a / b if b else empty
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        iou=safe(tp, tp + fp + fn, 1.0),
        dice=safe(2 * tp, 2 * tp + fp + fn, 1.0),
        precision=safe(tp, tp + fp, 1.0 if fn == 0 else 0.0),
        recall=safe(tp, tp + fn, 1.0),
        accuracy=(tp + tn) / gt.size,
        bf1=boundary_f1(gt, pred, tol_px),
    )


def bootstrap_ci(values, rng, n=N_BOOTSTRAP):
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


# =========================
# VISUALISATIE
# =========================
def draw_comparison(img, gt, pred, model_label, m):
    out = img.astype(np.float32)
    for mask, color in ((gt, GT_COLOR), (pred, PRED_COLOR)):
        out[mask] = (1 - ALPHA) * out[mask] + ALPHA * np.array(color, np.float32)
    out = out.astype(np.uint8)
    for mask, color in ((gt, GT_COLOR), (pred, PRED_COLOR)):
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, color, 3, cv2.LINE_AA)

    lines = [("Ground truth", GT_COLOR), (model_label, PRED_COLOR),
             (f"IoU {m['iou']:.3f}  Dice {m['dice']:.3f}  BF1 {m['bf1']:.3f}", (255, 255, 255))]
    cv2.rectangle(out, (0, 0), (out.shape[1], 12 + 28 * len(lines)), (0, 0, 0), -1)
    for i, (text, color) in enumerate(lines):
        y = 30 + 28 * i
        if i < 2:
            cv2.rectangle(out, (10, y - 16), (30, y + 2), color, -1)
        cv2.putText(out, text, (40 if i < 2 else 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return out


# =========================
# INSTANCE-NIVEAU mAP (Ultralytics)
# =========================
def mask_map(model, items, data_dir, imgsz):
    """Mask mAP50 en mAP50-95 met de ground truth geremapt naar de pad-klasse van het model."""
    target = min(path_ids(model.names))
    tmp = tempfile.mkdtemp(prefix="val_")
    try:
        os.makedirs(os.path.join(tmp, "images"))
        os.makedirs(os.path.join(tmp, "labels"))
        for img_path, polys in items:
            name = os.path.splitext(os.path.basename(img_path))[0]
            shutil.copy(img_path, os.path.join(tmp, "images", name + ".jpg"))
            with open(os.path.join(tmp, "labels", name + ".txt"), "w") as f:
                for p in polys:
                    f.write(f"{target} " + " ".join(f"{v:.6f}" for v in p.ravel()) + "\n")
        yaml_path = os.path.join(tmp, "data.yaml")
        with open(yaml_path, "w") as f:
            f.write(f"path: {tmp}\ntrain: images\nval: images\nnames:\n")
            for i in sorted(model.names):
                f.write(f"  {i}: {model.names[i]}\n")
        r = model.val(data=yaml_path, imgsz=imgsz, batch=1, plots=False, verbose=False,
                      project=tmp, name="val", classes=[target])
        return float(r.seg.map50), float(r.seg.map)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =========================
# HOOFDPROGRAMMA
# =========================
def evaluate(model_path, items, args, vis_dir, rng):
    model = YOLO(model_path)
    label = os.path.splitext(os.path.basename(model_path))[0]
    pids = path_ids(model.names)
    print(f"\n== {label}  pad-klassen: {[model.names[i] for i in sorted(pids)]}")

    first = cv2.imread(items[0][0])
    model.predict(source=first, imgsz=args.imgsz, verbose=False)  # warm-up

    rows, times = [], []
    for img_path, polys in items:
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        gt = polys_to_mask(polys, h, w)

        res = model.predict(source=img, conf=args.conf, imgsz=args.imgsz,
                            retina_masks=True, verbose=False)[0]
        times.append(sum(res.speed.values()))
        pred = np.zeros((h, w), bool)
        if res.masks is not None:
            keep = [i for i, c in enumerate(res.boxes.cls.tolist()) if int(c) in pids]
            if keep:
                pred = (res.masks.data[keep].cpu().numpy() > 0.5).any(axis=0)
                if pred.shape != (h, w):
                    pred = cv2.resize(pred.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)

        tol = max(1, round(args.boundary_tol * np.hypot(h, w)))
        m = pixel_metrics(gt, pred, tol)
        m["image"] = os.path.basename(img_path)
        m["detected"] = int(pred.any())
        rows.append(m)
        cv2.imwrite(os.path.join(vis_dir, m["image"]), draw_comparison(img, gt, pred, label, m))

    with open(os.path.join(args.results, f"per_image_{label}.csv"), "w", newline="") as f:
        keys = ["image", "iou", "dice", "precision", "recall", "accuracy", "bf1",
                "detected", "tp", "fp", "fn", "tn"]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    col = lambda k: np.array([r[k] for r in rows], float)
    tp, fp, fn = (col(k).sum() for k in ("tp", "fp", "fn"))
    s = {"model": label, "n": len(rows)}
    for k in ("iou", "dice", "precision", "recall", "accuracy", "bf1"):
        s[k], s[k + "_sd"] = col(k).mean(), col(k).std(ddof=1) if len(rows) > 1 else 0.0
    s["iou_ci"], s["dice_ci"] = bootstrap_ci(col("iou"), rng), bootstrap_ci(col("dice"), rng)
    s["iou_dataset"] = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    s["detection_rate"] = col("detected").mean()
    s["ms"] = float(np.mean(times))
    s["map50"], s["map"] = (mask_map(model, items, args.data, args.imgsz)
                            if not args.no_map else (np.nan, np.nan))
    print(f"   mIoU {s['iou']:.3f}  Dice {s['dice']:.3f}  BF1 {s['bf1']:.3f}  "
          f"mask mAP50 {s['map50']:.3f}")
    return s


def write_tables(summaries, args, n_images, excluded, hw):
    pct = lambda v: f"{100 * v:.1f}"
    pm = lambda s, k: f"{pct(s[k])} ± {pct(s[k + '_sd'])}"
    ci = lambda s, k: f"[{pct(s[k + '_ci'][0])}, {pct(s[k + '_ci'][1])}]"
    headers = ["Model", "mIoU (%)", "95% CI", "Dataset IoU (%)", "Dice (%)", "Precision (%)",
               "Recall (%)", "Boundary F1 (%)", "Pixel acc. (%)", "Mask mAP50 (%)",
               "Mask mAP50-95 (%)", "Detected (%)", "Time (ms)"]
    table = [[s["model"], pm(s, "iou"), ci(s, "iou"), pct(s["iou_dataset"]), pm(s, "dice"),
              pm(s, "precision"), pm(s, "recall"), pm(s, "bf1"), pm(s, "accuracy"),
              pct(s["map50"]), pct(s["map"]), pct(s["detection_rate"]), f"{s['ms']:.1f}"]
             for s in summaries]
    excl = (f" ({excluded} further frames excluded during manual verification because the "
            f"path was ambiguous)" if excluded else "")
    note = (f"Evaluated on {n_images} manually verified frames{excl} (path class); frames "
            f"without a prediction count as IoU 0. Pixel metrics: "
            f"mean ± SD over frames at confidence {args.conf}, input size {args.imgsz}; 95% CI "
            f"by bootstrap ({N_BOOTSTRAP} resamples) of the mean IoU; Boundary F1 tolerance "
            f"{100 * args.boundary_tol:.1f}% of the image diagonal (contour pixels within "
            f"{BORDER_PX} px of the frame edge ignored); mask mAP over all "
            f"confidence thresholds. Time = pre-process + inference + post-process on {hw}.")

    print("\n" + tabulate(table, headers, tablefmt="github"))
    print("\n" + note)

    with open(os.path.join(args.results, "summary.md"), "w", encoding="utf-8") as f:
        f.write(tabulate(table, headers, tablefmt="github") + "\n\n" + note + "\n")

    with open(os.path.join(args.results, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        keys = ["model", "n", "iou", "iou_sd", "iou_ci_low", "iou_ci_high", "iou_dataset",
                "dice", "dice_sd", "dice_ci_low", "dice_ci_high", "precision", "precision_sd",
                "recall", "recall_sd", "bf1", "bf1_sd", "accuracy", "accuracy_sd",
                "map50", "map", "detection_rate", "ms"]
        wr = csv.writer(f)
        wr.writerow(keys)
        for s in summaries:
            s = dict(s, iou_ci_low=s["iou_ci"][0], iou_ci_high=s["iou_ci"][1],
                     dice_ci_low=s["dice_ci"][0], dice_ci_high=s["dice_ci"][1])
            wr.writerow([s[k] for k in keys])

    tex_pm = lambda s, k: f"{pct(s[k])} $\\pm$ {pct(s[k + '_sd'])}"
    esc = lambda t: t.replace("_", r"\_")
    with open(os.path.join(args.results, "summary.tex"), "w", encoding="utf-8") as f:
        f.write("% requires \\usepackage{booktabs}\n\\begin{table*}[t]\n\\centering\n")
        f.write(f"\\caption{{{esc(note)}}}\n\\label{{tab:generalization}}\n")
        f.write("\\begin{tabular}{lccccccccc}\n\\toprule\n")
        f.write("Model & mIoU & 95\\% CI & Dice & Precision & Recall & Boundary F1 "
                "& mAP$_{50}^{mask}$ & mAP$_{50:95}^{mask}$ & ms \\\\\n\\midrule\n")
        for s in summaries:
            f.write(f"{esc(s['model'])} & {tex_pm(s, 'iou')} & {ci(s, 'iou')} & "
                    f"{tex_pm(s, 'dice')} & {tex_pm(s, 'precision')} & {tex_pm(s, 'recall')} & "
                    f"{tex_pm(s, 'bf1')} & {pct(s['map50'])} & {pct(s['map'])} & "
                    f"{s['ms']:.1f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    print(f"\nTabellen bewaard in {args.results}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=MODELS)
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--boundary-tol", type=float, default=BOUNDARY_TOL)
    ap.add_argument("--no-map", action="store_true", help="mask mAP niet berekenen")
    args = ap.parse_args()
    args.results = os.path.join(args.out, "results")
    os.makedirs(args.results, exist_ok=True)

    items, excluded = load_dataset(args.data)
    print(f"{len(items)} geannoteerde beelden in {args.data}"
          + (f", {excluded} manueel uitgesloten" if excluded else ""))
    hw = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
          else f"CPU ({platform.processor() or platform.machine()})")
    rng = np.random.default_rng(SEED)

    summaries = []
    for model_path in args.model:
        # Eén model: beelden direct in validated\, meerdere: validated\<model>\
        vis_dir = args.out if len(args.model) == 1 else os.path.join(
            args.out, os.path.splitext(os.path.basename(model_path))[0])
        os.makedirs(vis_dir, exist_ok=True)
        summaries.append(evaluate(model_path, items, args, vis_dir, rng))

    write_tables(summaries, args, len(items), excluded, hw)


if __name__ == "__main__":
    main()
