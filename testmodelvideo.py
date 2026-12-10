"""
Analyseer een video met een YOLO-segmentatiemodel en bewaar alle beelden
waarin een pad gedetecteerd wordt met meer dan 95% zekerheid.
Per beeld wordt ook de annotatie (pad-polygonen) bewaard met dezelfde naam,
in YOLO-segmentatieformaat (.txt), om manueel te controleren als ground truth.
In de submap 'annotated' komt hetzelfde beeld met de annotatie erop getekend.

Gebruik:
    python testmodelvideo.py
    python testmodelvideo.py --skip 3            (elk 3e beeld analyseren, sneller)
    python testmodelvideo.py --conf 0.9          (andere drempel)
    python testmodelvideo.py --video ander.mp4 --model models\\laerbeekbos.pt
"""
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# INSTELLINGEN
# =========================
MODEL_PATH = "models\\laerbeekbosAutumn.pt"
VIDEO_PATH = "testfiles\\LaerbeekbosWalk.mp4"
OUTPUT_DIR = "testfiles\\pictures"
CONF = 0.95        # een beeld wordt bewaard als een pad met meer dan deze zekerheid gedetecteerd wordt
ANNOT_CONF = 0.5   # in de annotatie komen alle pad-polygonen met minstens deze zekerheid
SIMPLIFY_PX = 2.0  # polygonen vereenvoudigen (max. afwijking in pixels), 0 = alle punten houden
ANNOTATED_SUBDIR = "annotated"  # submap met de beelden waarop de annotatie getekend is
ALPHA = 0.4        # transparantie van het masker in de gevisualiseerde beelden


def detect_paths(model, frame, path_classes, annot_conf, simplify_px):
    """Geeft (hoogste pad-zekerheid, lijst van (klasse, score, genormaliseerde polygoon))."""
    h, w = frame.shape[:2]
    best, polygons = 0.0, []
    for result in model.predict(source=frame, conf=annot_conf, save=False,
                                verbose=False, retina_masks=True):
        if result.boxes is None or result.masks is None:
            continue
        for cls_id, score, poly in zip(result.boxes.cls.tolist(),
                                       result.boxes.conf.tolist(),
                                       result.masks.xy):
            cls_id = int(cls_id)
            if path_classes and cls_id not in path_classes:
                continue
            best = max(best, score)
            if simplify_px > 0 and len(poly) >= 3:
                poly = cv2.approxPolyDP(poly.reshape(-1, 1, 2).astype(np.float32),
                                        simplify_px, True).reshape(-1, 2)
            if len(poly) >= 3:
                polygons.append((cls_id, score, poly / (w, h)))
    return best, polygons


def write_yolo_seg(txt_path, polygons):
    """Schrijf polygonen in YOLO-segmentatieformaat: <klasse> x1 y1 x2 y2 ... (0-1)."""
    with open(txt_path, "w") as f:
        for cls_id, _, poly in polygons:
            coords = " ".join(f"{v:.6f}" for xy in poly for v in xy)
            f.write(f"{cls_id} {coords}\n")


def draw_annotation(frame, polygons, class_names):
    """Teken de annotatie-polygonen (masker, rand, hoekpunten, label) op een kopie van het beeld."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    shapes = []
    for i, (cls_id, score, poly) in enumerate(polygons):
        pts = np.round(poly * (w, h)).astype(np.int32).reshape(-1, 1, 2)
        hue = int(180 * i / max(1, len(polygons)))
        color = tuple(int(c) for c in cv2.cvtColor(
            np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0])
        cv2.fillPoly(overlay, [pts], color)
        shapes.append((pts, color, f"{class_names[cls_id]} {score:.2f}"))

    output = cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0)
    for pts, color, label in shapes:
        cv2.polylines(output, [pts], True, color, 2, cv2.LINE_AA)
        for (x, y) in pts.reshape(-1, 2):
            cv2.circle(output, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
        x, y = pts.reshape(-1, 2).min(axis=0)
        org = (int(x), max(20, int(y) - 10))
        cv2.putText(output, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(output, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=VIDEO_PATH)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--out", default=OUTPUT_DIR)
    ap.add_argument("--conf", type=float, default=CONF, help="minimale pad-zekerheid")
    ap.add_argument("--annot-conf", type=float, default=ANNOT_CONF,
                    help="minimale zekerheid van een polygoon in de annotatie")
    ap.add_argument("--simplify", type=float, default=SIMPLIFY_PX,
                    help="polygoon-vereenvoudiging in pixels (0 = uit)")
    ap.add_argument("--skip", type=int, default=1, help="analyseer elk N-de beeld")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Kon video niet openen: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {w}x{h}, {fps:.0f} fps, {n_frames} beelden ({n_frames / fps:.0f} s)")

    model = YOLO(args.model)
    # Klassen die als "pad" tellen: alles met "path" in de naam.
    # Heeft het model zo'n klasse niet, dan telt elke detectie als pad.
    path_classes = {i for i, n in model.names.items() if "path" in n.lower()}
    print(f"Model: {args.model}  pad-klassen: "
          f"{[model.names[i] for i in path_classes] or 'alle klassen'}")

    annotated_dir = os.path.join(args.out, ANNOTATED_SUBDIR)
    os.makedirs(annotated_dir, exist_ok=True)
    # Klassenlijst naast de annotaties, zodat annotatietools de klasse-id's kennen
    with open(os.path.join(args.out, "classes.txt"), "w") as f:
        f.write("\n".join(model.names[i] for i in sorted(model.names)) + "\n")
    base = os.path.splitext(os.path.basename(args.video))[0]

    analysed = saved = 0
    frame_idx = -1
    t_start = time.time()

    while True:
        # skip-1 beelden overslaan (grab is goedkoper dan read)
        for _ in range(args.skip - 1):
            if not cap.grab():
                break
            frame_idx += 1
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        analysed += 1

        score, polygons = detect_paths(model, frame, path_classes, args.annot_conf,
                                       args.simplify)
        if score > args.conf:
            name = f"{base}_{frame_idx:06d}"
            cv2.imwrite(os.path.join(args.out, name + ".jpg"), frame)
            write_yolo_seg(os.path.join(args.out, name + ".txt"), polygons)
            cv2.imwrite(os.path.join(annotated_dir, name + ".jpg"),
                        draw_annotation(frame, polygons, model.names))
            saved += 1

        if analysed % 50 == 0:
            elapsed = time.time() - t_start
            print(f"  beeld {frame_idx}/{n_frames} ({frame_idx / fps:.1f}s)  "
                  f"bewaard: {saved}  {analysed / elapsed:.1f} beelden/s")

    cap.release()
    print(f"Klaar. {analysed} beelden geanalyseerd, {saved} beelden met pad "
          f"> {args.conf:.0%} bewaard in {args.out}")


if __name__ == "__main__":
    main()
