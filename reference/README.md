# reference/: original TensorFlow PAB (archived, not run)

**Kept as a record only.** The project runs on PyTorch alone; nothing in `crosswatch/`, `scripts/` or `tests/`
imports TensorFlow, and `pyproject.toml` / `uv.lock` / `setup.sh` never install it. These scripts are how the PyTorch PCPA
port was checked against PAB's Keras code (results in the main README). To re-run them you would need a separate
TensorFlow environment (`pip install -r reference/requirements-tf.txt`, Linux + CUDA).

```bash
python reference/patch_pab.py --pab third_party/PedestrianActionBenchmark --pie third_party/PIE  # TF 2.16+ fixes
python reference/check_pcpa_port.py      # Keras PCPA weights -> PyTorch PCPA; outputs must match
python reference/build_pab_cache.py      # PAB-format crop cache, straight from MP4
python reference/run_pcpa_keras.py       # PAB's own train/test; writes runs/pcpa_keras/test_preds.csv
```

Patches applied to PAB: legacy Keras 2 (`tf_keras`), `Adam(lr=)` → `learning_rate=`, and the test-time
data generator returns `(X, dummy_y)` because newer Keras misreads a bare input list.
