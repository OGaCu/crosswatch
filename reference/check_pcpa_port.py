"""Prove the PyTorch PCPA equals PAB's Keras PCPA. Needs TensorFlow + tf_keras (see reference/README.md).

1. Builds PAB's Keras PCPA, copies every weight into crosswatch.pcpa.PCPA, and compares
   - parameter counts,
   - outputs on random inputs (inference mode),
   - the regularisation terms Keras adds to the loss.
2. Checks the 'released' image mode against PAB's own DataGenerator on real cached crops
   (if a PAB crop cache exists from reference/build_pab_cache.py).

    python reference/check_pcpa_port.py
"""
import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crosswatch import config as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(C.PAB_DIR))
cwd = os.getcwd(); os.chdir(C.PAB_DIR)
from action_predict import PCPA as KerasPCPA, DataGenerator  # noqa: E402
os.chdir(cwd)
from crosswatch.pcpa import PCPA  # noqa: E402


def gru(tg, kl):
    k, rk, b = [w.numpy() for w in kl.weights]
    H = rk.shape[0]
    zrh = lambda m: np.concatenate([m[..., H:2 * H], m[..., :H], m[..., 2 * H:]], -1)  # noqa: E731  Keras z,r,h -> torch r,z,n
    tg.weight_ih_l0.data = torch.tensor(zrh(k).T.copy()); tg.weight_hh_l0.data = torch.tensor(zrh(rk).T.copy())
    tg.bias_ih_l0.data = torch.tensor(zrh(b[0]).copy()); tg.bias_hh_l0.data = torch.tensor(zrh(b[1]).copy())


def copy_weights(km, tm):
    L = {l.name: l for l in km.layers}
    for name, conv in tm.c3d.convs.items():
        k, b = L[name].get_weights()
        conv.weight.data = torch.tensor(k.transpose(4, 3, 0, 1, 2).copy()); conv.bias.data = torch.tensor(b)
    k, b = L["emb_c3d"].get_weights()
    tm.emb.weight.data = torch.tensor(k.T.copy()); tm.emb.bias.data = torch.tensor(b)
    # PAB names each modality's attention after the *previous* input type (an off-by-one in its naming only)
    att_names = {"pose": "_local_box", "box": "_pose", "speed": "_box"}
    for m in tm.modalities:
        gru(tm.grus[m], L[f"enc_{m}"])
        tm.att[m].score.weight.data = torch.tensor(L["attention_score_vec" + att_names[m]].get_weights()[0].T.copy())
        tm.att[m].vec.weight.data = torch.tensor(L["attention_vector" + att_names[m]].get_weights()[0].T.copy())
    tm.mod_att.score.weight.data = torch.tensor(L["attention_score_vec_modality"].get_weights()[0].T.copy())
    tm.mod_att.vec.weight.data = torch.tensor(L["attention_vector_modality"].get_weights()[0].T.copy())
    k, b = L["output_dense"].get_weights()
    tm.out.weight.data = torch.tensor(k.T.copy()); tm.out.bias.data = torch.tensor(b)


def main():
    ok = True
    kp = KerasPCPA(num_hidden_units=256, global_pooling="avg", regularizer_val=0.0001, cell_type="gru", backbone="c3d")
    import contextlib, io  # noqa: E401
    with contextlib.redirect_stdout(io.StringIO()):
        km = kp.get_model({"data_sizes": [(16, 112, 112, 3), (16, 36), (16, 4), (16, 1)],
                           "data_types": ["local_box", "pose", "box", "speed"]})
    tm = PCPA().eval()
    nk, nt = km.count_params(), sum(p.numel() for p in tm.parameters())
    print(f"parameters      keras {nk:,}  torch {nt:,}  ->", "OK" if nk == nt else "MISMATCH"); ok &= nk == nt
    copy_weights(km, tm)

    rng = np.random.default_rng(0)
    B = 4
    x = {"crops": rng.uniform(0, 255, (B, 16, 112, 112, 3)).astype(np.float32),
         "pose": rng.uniform(0, 1, (B, 16, 36)).astype(np.float32),
         "box": rng.uniform(0, 1900, (B, 16, 4)).astype(np.float32),
         "speed": rng.uniform(0, 50, (B, 16, 1)).astype(np.float32)}
    pk = km([x["crops"], x["pose"], x["box"], x["speed"]], training=False).numpy().reshape(-1)
    with torch.no_grad():
        logit = tm({k: torch.tensor(v) for k, v in x.items()})
        pt = torch.sigmoid(logit).numpy()
    d = np.abs(pk - pt).max()
    print(f"outputs         keras {np.round(pk, 5)}\n                torch {np.round(pt, 5)}  max diff {d:.2e} ->",
          "OK" if d < 1e-4 else "MISMATCH"); ok &= d < 1e-4

    rk = float(sum(l.numpy() for l in km.losses))
    with torch.no_grad():
        rt = float(tm.regularization_loss(torch.sigmoid(logit)))
    rel = abs(rk - rt) / abs(rk)
    print(f"regularisation  keras {rk:.6f}  torch {rt:.6f} (rel diff {rel:.1e}) ->", "OK" if rel < 1e-3 else "MISMATCH")
    ok &= rel < 1e-3

    # 'released' image mode vs PAB's DataGenerator on real cached crops
    files = sorted(glob.glob(str(C.PAB_DIR / "data/features/pie/local_box_c3d_raw/*/*/*.pkl")))[:16]
    if len(files) == 16:
        gen = DataGenerator(data=[[files]], labels=np.zeros((1, 1)), data_sizes=[(16, 112, 112, 3)], process=True,
                            global_pooling="avg", input_type_list=["local_box"], batch_size=1, shuffle=False,
                            to_fit=False)
        pab_x = gen._generate_X(np.array([0]))[0][0]                     # what PAB feeds C3D
        import pickle
        crops = np.stack([pickle.load(open(f, "rb")) for f in files]).astype(np.float64)
        ours = np.broadcast_to(crops.mean(axis=(1, 2))[:, None, None, :].astype(np.float32), crops.shape)
        d = np.abs(pab_x - ours).max()
        flat = all(np.ptp(pab_x[t].reshape(-1, 3), axis=0).max() == 0 for t in range(16))
        print(f"released mode   PAB generator gives one flat colour per frame: {flat}; "
              f"our transform max diff {d:.2e} ->", "OK" if d < 1e-3 else "MISMATCH")
        ok &= d < 1e-3
    else:
        print("released mode   skipped (no PAB crop cache; run reference/build_pab_cache.py)")
    print("\nPORT VERIFIED" if ok else "\nPORT MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
