"""
Interactief pad-annotaties maken voor alle afbeeldingen in de root van testfiles,
zodat ze als ground truth gebruikt kunnen worden met validatemodel.py.

Per afbeelding toont het venster de voorspelde pad-polygonen. De schuifbalk start op de
zekerheid van de sterkste detectie; pas aan indien nodig en bevestig of negeer het beeld.

Toetsen:
    Enter / j   bevestigen  -> beeld + annotatie worden bewaard (bruikbaar voor validatie)
    i / n       negeren     -> beeld wordt NIET gebruikt voor validatie
    b           terug naar het vorige beeld (de beslissing daarvan wordt ongedaan gemaakt)
    q / Esc     stoppen (alles tot nu toe is bewaard; later verdergaan waar je was)

Resultaat in testfiles\\pictures:
    <naam>.jpg            origineel beeld (alleen bevestigde beelden)
    <naam>.txt            annotatie in YOLO-segmentatieformaat
    annotated\\<naam>.jpg  beeld met de annotatie erop getekend
    classes.txt           klassenlijst van het model
    review.csv            beslissing per beeld (confirmed/ignored), gekozen zekerheid, aantal polygonen

Gebruik:
    python annotateimages.py
    python annotateimages.py --auto      (zonder venster: alles bevestigen met --annot-conf)
"""
import argparse
import csv
import os

import cv2
import numpy as np
from ultralytics import YOLO

from testmodelvideo import ANNOT_CONF, ANNOTATED_SUBDIR, SIMPLIFY_PX, MODEL_PATH, \
    detect_paths, draw_annotation, write_yolo_seg

# =========================
# INSTELLINGEN
# =========================
INPUT_DIR = "testfiles"
OUTPUT_DIR = "testfiles\\pictures"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
REVIEW_FILE = "review.csv"
MIN_CONF = 0.01          # laagste zekerheid die de schuifbalk kan tonen
DISPLAY_WIDTH = 640      # beeld wordt verkleind tot maximaal 640x480 pixels
DISPLAY_HEIGHT = 480
WINDOW = "Annotatie controleren"
TRACKBAR = "Zekerheid %"
FIELDS = ["image", "decision", "conf", "polygons", "max_score"]


# =========================
# REVIEW-BESTAND (voortgang)
# =========================
def load_review(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def save_review(path, review):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(review.values())


def output_paths(out_dir, name):
    return (os.path.join(out_dir, name + ".jpg"),
            os.path.join(out_dir, name + ".txt"),
            os.path.join(out_dir, ANNOTATED_SUBDIR, name + ".jpg"))


def remove_outputs(out_dir, name):
    for p in output_paths(out_dir, name):
        if os.path.isfile(p):
            os.remove(p)


def confirm(out_dir, name, img, polygons, class_names):
    img_path, txt_path, ann_path = output_paths(out_dir, name)
    cv2.imwrite(img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    write_yolo_seg(txt_path, polygons)
    cv2.imwrite(ann_path, draw_annotation(img, polygons, class_names))


# =========================
# WEERGAVE
# =========================
def put_text(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render(img, polygons, all_dets, conf, class_names, header, previous):
    # eerst verkleinen, dan tekenen (polygonen zijn genormaliseerd), zodat lijnen en labels leesbaar blijven
    h, w = img.shape[:2]
    scale = min(DISPLAY_HEIGHT / h, DISPLAY_WIDTH / w, 1.0)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    small = draw_annotation(small, polygons, class_names)
    # gecentreerd op een vast canvas, zodat ook staande beelden ruimte laten voor de tekst
    view = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), np.uint8)
    y0, x0 = (DISPLAY_HEIGHT - small.shape[0]) // 2, (DISPLAY_WIDTH - small.shape[1]) // 2
    view[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small

    scores = ", ".join(f"{s:.2f}" for _, s, _ in sorted(all_dets, key=lambda d: -d[1])[:5])
    lines = [(header, (255, 255, 255)),
             (f"zekerheid >= {conf:.2f}: {len(polygons)} polygoon(en)   "
              f"detecties: {scores or 'geen'}", (0, 255, 255)),
             ("Enter/j = bevestigen   i/n = negeren   b = terug   q = stoppen", (200, 200, 200))]
    if previous:
        lines.append((f"eerder: {previous['decision']} (zekerheid {previous['conf']})",
                      (0, 200, 255)))
    if not polygons:
        lines.append(("GEEN PAD - bevestigen betekent: ground truth zonder pad", (0, 0, 255)))
    panel = np.zeros((8 + 20 * len(lines), DISPLAY_WIDTH, 3), np.uint8)
    for i, (text, color) in enumerate(lines):
        put_text(panel, text, (8, 20 + 20 * i), 0.45, color)
    return np.vstack([panel, view])


def review_image(img, dets, class_names, header, previous):
    """Toon het beeld met schuifbalk; geeft (toets-actie, zekerheid, polygonen)."""
    if previous:
        start = int(round(float(previous["conf"]) * 100))
    else:
        # start op de zekerheid van de sterkste detectie (afgerond naar beneden, zodat die zichtbaar is)
        best = max((d[1] for d in dets), default=MIN_CONF)
        start = int(np.floor(best * 100))
    cv2.setTrackbarPos(TRACKBAR, WINDOW, max(1, min(99, start)))
    last_conf, view = None, None
    while True:
        conf = max(MIN_CONF, cv2.getTrackbarPos(TRACKBAR, WINDOW) / 100)
        polygons = [d for d in dets if d[1] >= conf]
        if conf != last_conf:
            view = render(img, polygons, dets, conf, class_names, header, previous)
            last_conf = conf
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit", conf, polygons
        if key in (13, 10, ord('j'), ord('y')):
            return "confirmed", conf, polygons
        if key in (ord('i'), ord('n')):
            return "ignored", conf, polygons
        if key == ord('b'):
            return "back", conf, polygons
        if key in (ord('q'), 27):
            return "quit", conf, polygons


# =========================
# HOOFDPROGRAMMA
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT_DIR)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--out", default=OUTPUT_DIR)
    ap.add_argument("--simplify", type=float, default=SIMPLIFY_PX,
                    help="polygoon-vereenvoudiging in pixels (0 = uit)")
    ap.add_argument("--auto", action="store_true",
                    help="zonder venster alles bevestigen met --annot-conf")
    ap.add_argument("--annot-conf", type=float, default=ANNOT_CONF,
                    help="zekerheid voor --auto")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.input)
                   if f.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(args.input, f)))
    if not files:
        raise FileNotFoundError(f"Geen afbeeldingen gevonden in {args.input}")
    names = [os.path.splitext(f)[0] for f in files]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"Dubbele bestandsnamen (andere extensie): {sorted(dupes)}")

    model = YOLO(args.model)
    path_classes = {i for i, n in model.names.items() if "path" in n.lower()}
    print(f"Model: {args.model}  pad-klassen: "
          f"{[model.names[i] for i in path_classes] or 'alle klassen'}")

    os.makedirs(os.path.join(args.out, ANNOTATED_SUBDIR), exist_ok=True)
    with open(os.path.join(args.out, "classes.txt"), "w") as f:
        f.write("\n".join(model.names[i] for i in sorted(model.names)) + "\n")
    review_path = os.path.join(args.out, REVIEW_FILE)
    review = load_review(review_path)

    todo = [fn for fn in files if fn not in review]
    print(f"{len(files)} afbeeldingen, {len(files) - len(todo)} al beoordeeld, "
          f"{len(todo)} te doen.")
    if not todo:
        print(f"Alles is al beoordeeld. Verwijder {review_path} om opnieuw te beginnen.")
        return

    if not args.auto:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar(TRACKBAR, WINDOW, int(round(ANNOT_CONF * 100)), 99, lambda v: None)
        cv2.setTrackbarMin(TRACKBAR, WINDOW, 1)

    queue = list(todo)    # beelden van deze sessie, in volgorde
    previous = {}         # eerdere keuze van beelden waarnaar teruggegaan is (startwaarde schuifbalk)
    pos = 0
    while pos < len(queue):
        fn = queue[pos]
        name = os.path.splitext(fn)[0]
        img = cv2.imread(os.path.join(args.input, fn))
        if img is None:
            print(f"Overgeslagen (kon niet laden): {fn}")
            queue.pop(pos)
            continue

        # Eén keer voorspellen met een lage drempel; de schuifbalk filtert daarna zonder nieuwe inferentie
        _, dets = detect_paths(model, img, path_classes, MIN_CONF, args.simplify)

        if args.auto:
            action, conf = "confirmed", args.annot_conf
            polygons = [d for d in dets if d[1] >= conf]
        else:
            header = f"[{len(review) + 1}/{len(files)}] {fn}"
            action, conf, polygons = review_image(img, dets, model.names, header,
                                                  previous.get(fn))

        if action == "quit":
            break
        if action == "back":
            if pos == 0:
                print("Geen vorig beeld in deze sessie.")
                continue
            pos -= 1
            prev = queue[pos]
            previous[prev] = review.pop(prev)
            remove_outputs(args.out, os.path.splitext(prev)[0])
            save_review(review_path, review)
            continue

        remove_outputs(args.out, name)
        if action == "confirmed":
            confirm(args.out, name, img, polygons, model.names)
        review[fn] = {"image": fn, "decision": action, "conf": f"{conf:.2f}",
                      "polygons": len(polygons),
                      "max_score": f"{max((d[1] for d in dets), default=0):.3f}"}
        save_review(review_path, review)
        print(f"{fn}: {action} (zekerheid {conf:.2f}, {len(polygons)} polygoon(en))")
        pos += 1

    if not args.auto:
        cv2.destroyAllWindows()
    n_conf = sum(r["decision"] == "confirmed" for r in review.values())
    n_ign = sum(r["decision"] == "ignored" for r in review.values())
    print(f"\n{len(review)}/{len(files)} beoordeeld: {n_conf} bevestigd, {n_ign} genegeerd. "
          f"Resultaat in {args.out}")


if __name__ == "__main__":
    main()
