"""Anchor a verify round manually: zip submission/, submit to Kaggle, update
verified_base.json + root submission.zip. Use after a round's KEEP merge
completed but the script crashed before anchoring.

Usage: python3 scripts/anchor_round.py <round-name>
"""
import json
import os
import pathlib
import shutil
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    rnd = sys.argv[1]
    import kaggle_verify_loop as KVL
    zp = ROOT / "tmp" / f"anchor_{rnd}" / "submission.zip"
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "submission").glob("task*.onnx")):
            z.write(f, arcname=f.name)
    n = len(list((ROOT / "submission").glob("task*.onnx")))
    assert n == 400, f"submission/ has {n} files, expected 400"
    os.environ["VFY_SALT"] = rnd
    s = KVL.submit_score(zp, f"anchor {rnd} (verified merge)")
    print(f"anchor score: {s}")
    if s is not None:
        json.dump({"score": s, "round": rnd},
                  open(ROOT / "work" / "verified_base.json", "w"))
        shutil.copy(zp, ROOT / "submission.zip")
        print(f"verified_base.json + submission.zip updated to {s} ({rnd})")


if __name__ == "__main__":
    main()
