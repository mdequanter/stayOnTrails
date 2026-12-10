import os
import shutil
import cv2
import numpy as np
import time
from ultralytics import YOLO

# =========================
# INSTELLINGEN
# =========================
MODEL_PATH = "models\\laerbeekbos.pt"
FOLDER = "testfiles"  # map met afbeeldingen voor analyse
CONF = 0.5  # confidence threshold voor detecties
ALPHA = 0.4
SHOW_LABELS = True
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
TARGET_SIZE = (640, 480)  # (breedte, hoogte) voor analyse
PATH_DIR = os.path.join(FOLDER, "path")        # pad gevonden
NO_PATH_DIR = os.path.join(FOLDER, "no_path")  # geen pad gevonden
POLY_DIR = os.path.join(PATH_DIR, "poly")      # visualisatie met polygonen


# =========================
# MODEL LADEN
# =========================
model = YOLO(MODEL_PATH)

# Klassen die als "pad" tellen: alles met "path" in de naam (bv. 'Path-oxod').
# Heeft het model zo'n klasse niet, dan telt elk segment als pad.
PATH_CLASSES = {i for i, n in model.names.items() if "path" in n.lower()}
print(f"Pad-klassen: {[model.names[i] for i in PATH_CLASSES] or 'alle klassen'}")

os.makedirs(PATH_DIR, exist_ok=True)
os.makedirs(NO_PATH_DIR, exist_ok=True)
os.makedirs(POLY_DIR, exist_ok=True)


def move_unique(src, dst_dir):
    """Verplaats src naar dst_dir zonder een bestaand bestand te overschrijven."""
    base, ext = os.path.splitext(os.path.basename(src))
    dst = os.path.join(dst_dir, base + ext)
    n = 1
    while os.path.exists(dst):
        dst = os.path.join(dst_dir, f"{base}_{n}{ext}")
        n += 1
    shutil.move(src, dst)
    return dst

# =========================
# BESTANDEN ZOEKEN
# =========================
files = sorted(f for f in os.listdir(FOLDER)
               if f.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(FOLDER, f)))
if not files:
    raise FileNotFoundError(f"Geen afbeeldingen gevonden in: {FOLDER}")

# Warm-up zodat de eerste meting niet vertekend is
warmup = cv2.imread(os.path.join(FOLDER, files[0]))
if warmup is not None:
    warmup = cv2.resize(warmup, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    model.predict(source=warmup, conf=CONF, verbose=False, retina_masks=True)

print(f"{len(files)} afbeeldingen gevonden. Toets = volgende, q/Esc = stoppen.")

for idx, filename in enumerate(files, start=1):
    path = os.path.join(FOLDER, filename)
    image = cv2.imread(path)
    if image is None:
        print(f"Overgeslagen (kon niet laden): {path}")
        continue

    # Omzetten naar 640x480 voor analyse
    image = cv2.resize(image, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # =========================
    # INFERENTIE (timing meten)
    # =========================
    start_time = time.time()
    results = model.predict(
        source=image,
        conf=CONF,
        save=False,
        verbose=False,
        retina_masks=True
    )
    total_time = (time.time() - start_time) * 1000  # ms

    # =========================
    # VISUALISATIE
    # =========================
    overlay = image.copy()
    outlines = []   # (pts, color) voor randen na het blenden
    labels = []     # (tekst, positie, color)
    inference_time = 0.0
    n_segments = 0
    path_found = False

    for result in results:
        inference_time = result.speed['inference']  # ms
        if result.masks is None:
            continue

        class_names = result.names
        polys = result.masks.xy
        n_segments += len(polys)

        for i, poly in enumerate(polys):
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            if len(pts) == 0:
                continue

            cls_id = int(result.boxes.cls[i].item()) if result.boxes is not None else -1
            score = float(result.boxes.conf[i].item()) if result.boxes is not None else 0.0

            if not PATH_CLASSES or cls_id in PATH_CLASSES:
                path_found = True

            # Unieke kleur per segment (HSV -> BGR)
            hue = int(180 * i / len(polys))
            color = tuple(int(c) for c in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR
            )[0][0])

            cv2.fillPoly(overlay, [pts], color)
            outlines.append((pts, color))

            if SHOW_LABELS and cls_id >= 0:
                x, y = pts[0][0]
                labels.append((f"{class_names[cls_id]} {score:.2f}",
                               (int(x), max(20, int(y) - 10)), color))

    # Transparantie toepassen, daarna randen en tekst scherp erover tekenen
    output = cv2.addWeighted(overlay, ALPHA, image, 1 - ALPHA, 0)

    for pts, color in outlines:
        cv2.polylines(output, [pts], True, color, 2)

    for text, pos, color in labels:
        cv2.putText(output, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)

    # =========================
    # TIMING / INFO TONEN
    # =========================
    cv2.putText(output, f"Inference: {inference_time:.1f} ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(output, f"Total: {total_time:.1f} ms", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(output, f"[{idx}/{len(files)}] {filename}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    verdict = "PAD" if path_found else "GEEN PAD"
    cv2.putText(output, verdict, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 0) if path_found else (0, 0, 255), 2, cv2.LINE_AA)

    # =========================
    # VERPLAATSEN
    # =========================
    dst = move_unique(path, PATH_DIR if path_found else NO_PATH_DIR)

    # Visualisatie (met polygonen) bewaren onder dezelfde naam als het verplaatste bestand
    if path_found:
        poly_path = os.path.join(POLY_DIR, os.path.splitext(os.path.basename(dst))[0] + ".jpg")
        cv2.imwrite(poly_path, output)

    print(f"[{idx}/{len(files)}] {filename}: {n_segments} segmenten, {verdict}, "
          f"inference {inference_time:.1f} ms, totaal {total_time:.1f} ms -> {dst}")

    # =========================
    # TONEN
    # =========================
    cv2.imshow("Segmentaties als polygonen", output)
    key = cv2.waitKey(0) & 0xFF
    if key in (ord('q'), 27):  # q of Esc
        break

cv2.destroyAllWindows()
