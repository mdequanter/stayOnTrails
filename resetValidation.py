"""
Zet de validatie terug naar de beginsituatie: verwijdert alle submappen van
testfiles (o.a. pictures, pictures\\annotated, pictures\\validated en de resultaten).
Alleen de bestanden in de root van testfiles (bv. de video's) blijven behouden.

LET OP: testfiles\\pictures bevat ook de manueel geverifieerde ground truth (*.txt).
Die is daarna weg. Maak eerst een kopie als je ze nog nodig hebt.

Gebruik:
    python resetValidation.py          (toont wat verwijderd wordt en vraagt bevestiging)
    python resetValidation.py --yes    (zonder bevestiging)
"""
import argparse
import os
import shutil

TESTFILES_DIR = "testfiles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=TESTFILES_DIR)
    ap.add_argument("--yes", action="store_true", help="niet om bevestiging vragen")
    args = ap.parse_args()

    if not os.path.isdir(args.dir):
        raise FileNotFoundError(f"Map niet gevonden: {args.dir}")

    entries = sorted(os.listdir(args.dir))
    to_remove = [e for e in entries if os.path.isdir(os.path.join(args.dir, e))]
    to_keep = [e for e in entries if e not in to_remove]

    if not to_remove:
        print("Niets te verwijderen.")
        return

    print("Wordt verwijderd:")
    for d in to_remove:
        path = os.path.join(args.dir, d)
        n = sum(len(files) for _, _, files in os.walk(path))
        print(f"  {path}\\  ({n} bestanden)")
    print("Blijft behouden:")
    for f in to_keep:
        print(f"  {os.path.join(args.dir, f)}")

    if not args.yes:
        answer = input("Doorgaan? [j/N] ").strip().lower()
        if answer not in ("j", "ja", "y", "yes"):
            print("Afgebroken, er is niets verwijderd.")
            return

    for d in to_remove:
        shutil.rmtree(os.path.join(args.dir, d))
    print(f"Klaar. {len(to_remove)} map(pen) verwijderd.")


if __name__ == "__main__":
    main()
