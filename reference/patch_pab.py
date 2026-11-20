"""Make PedestrianActionBenchmark (2021, TF 2.1-era) run on current TensorFlow + Python.

Idempotent: safe to run more than once.

    python reference/patch_pab.py --pab third_party/PedestrianActionBenchmark --pie third_party/PIE

What it changes
1. Forces Keras 2 (the `tf_keras` package) before TensorFlow is imported. PAB's code is written
   against `tensorflow.keras` 2.x and breaks on Keras 3, which TF >= 2.16 ships by default.
2. `Adam(lr=...)` -> `Adam(learning_rate=...)` (the `lr` alias was removed), and the test-time
   DataGenerator returns `(X, dummy_y)` instead of a bare input list (misread by newer Keras).
3. Copies the dataset interfaces `pie_data.py` (and `jaad_data.py` if the JAAD repo is given) into the
   PAB folder, as the PAB README asks you to do by hand.
"""
import argparse
import shutil
from pathlib import Path

HEADER = "import os; os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')  # crosswatch patch\n"


def patch_file(path: Path, replacements, add_header=False):
    src = path.read_text()
    new = src
    if add_header and HEADER not in new:
        new = HEADER + new
    for old, rep in replacements:
        new = new.replace(old, rep)
    if new != src:
        path.write_text(new)
        print(f"patched {path}")
    else:
        print(f"ok      {path} (already patched)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pab", required=True, type=Path)
    ap.add_argument("--pie", required=True, type=Path, help="clone of github.com/aras62/PIE")
    ap.add_argument("--jaad", type=Path, default=None, help="optional clone of github.com/ykotseruba/JAAD")
    a = ap.parse_args()

    for f in ["action_predict.py", "base_models.py", "utils.py", "test.py"]:
        if (a.pab / f).exists():
            patch_file(a.pab / f, [
                ("(lr=lr)", "(learning_rate=lr)"),
                # test-time generator returned a bare list of inputs; newer Keras reads a multi-item
                # list as (x, y, sample_weight, ...) and fails. Return (X, dummy_y) like training does;
                # predict() ignores y.
                ("        else:\n            return X\n\n    def _get_img_features",
                 "        else:\n            return X, np.zeros((len(indices), 1), dtype=np.float32)"
                 "  # crosswatch patch\n\n    def _get_img_features"),
                ("        else:\n            return (X,)  # crosswatch patch\n",          # upgrade earlier patch
                 "        else:\n            return X, np.zeros((len(indices), 1), dtype=np.float32)  # crosswatch patch\n"),
            ], add_header=True)

    patch_file(a.pab / "train_test.py", [], add_header=True)

    # Dataset interfaces (PAB expects them next to its scripts)
    src = a.pie / "utilities" / "pie_data.py"
    if not src.exists():
        src = a.pie / "pie_data.py"
    shutil.copy(src, a.pab / "pie_data.py"); print(f"copied  {src} -> {a.pab / 'pie_data.py'}")
    jaad_src = None
    if a.jaad is not None:
        jaad_src = a.jaad / "jaad_data.py"
    elif (a.pie / "utilities" / "jaad_data.py").exists():
        jaad_src = a.pie / "utilities" / "jaad_data.py"   # the PIE repo ships a copy
    if jaad_src is not None:
        shutil.copy(jaad_src, a.pab / "jaad_data.py"); print(f"copied  {jaad_src} -> {a.pab / 'jaad_data.py'}")


if __name__ == "__main__":
    main()
