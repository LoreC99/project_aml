"""Prepara HaMeR per la Parte 2: codice, dipendenze e checkpoint preaddestrato.

Uso: python hamer_setup.py [cartella] [mano]   (di default third_party/hamer)
     mano: mano_v1_2.zip o una cartella che contiene MANO_RIGHT.pkl e MANO_LEFT.pkl

Del repository ufficiale si usa solo il pacchetto `hamer` (ViT, testa MANO, loss).
Non servono il submodule ViTPose, detectron2 e mmcv: la demo li usa per trovare le mani
nelle immagini, ma i bounding box li ricaviamo dai joint 2D annotati di DexYCB.
"""
import os
import pickle
import re
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/geopavlakos/hamer.git"
COMMIT = "3a01849"  # versione fissata, per riproducibilita'
# Archivio della demo (6 GB): se ne estraggono solo i pesi di HaMeR, non quelli di ViTPose.
CKPT_URL = "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
# Dipendenze necessarie per importare hamer.models (torch, numpy e opencv sono gia' su Colab).
DEPS = ["pytorch-lightning", "yacs", "smplx==0.1.28", "timm", "einops", "pyrender", "trimesh"]
MANO_SITE = "https://mano.is.tue.mpg.de"


def _download_checkpoint(data_dir):
    """Scarica l'archivio in streaming: su disco finiscono solo i file estratti."""
    print(f"Scarico il checkpoint da {CKPT_URL} (6 GB, se ne tengono 2,6)...")
    with urllib.request.urlopen(CKPT_URL) as resp, tarfile.open(fileobj=resp, mode="r|gz") as t:
        for m in t:
            parts = Path(m.name).parts
            if "vitpose_ckpts" in parts or any(p.startswith(".") for p in parts):
                continue
            t.extract(m, data_dir.parent, filter="data")


MANO_FILES = ("MANO_RIGHT.pkl", "MANO_LEFT.pkl")


def _copy_mano(src, mano_dir):
    """Copia i modelli MANO da `src`: lo zip ufficiale (mano_v1_2.zip) o una cartella con i .pkl."""
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(f"MANO: {src} non esiste")
    mano_dir.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        for p in src.rglob("MANO_*.pkl"):
            if p.name in MANO_FILES:
                (mano_dir / p.name).write_bytes(p.read_bytes())
    else:
        with zipfile.ZipFile(src) as z:
            for name in MANO_FILES:
                (mano_dir / name).write_bytes(z.read(f"mano_v1_2/models/{name}"))


def _upload_mano(mano_dir):
    """Su Colab: chiede di caricare i file MANO con il pulsante di upload."""
    from google.colab import files
    print(f"Carica MANO_RIGHT.pkl e MANO_LEFT.pkl: sono nella cartella models di mano_v1_2.zip ({MANO_SITE}).")
    mano_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.upload().items():
        # files.upload li salva anche nella cartella corrente, cioe' nel repo: li togliamo da li'
        Path(name).unlink(missing_ok=True)
        # se il file era gia' stato caricato, Colab lo rinomina in "MANO_LEFT (1).pkl"
        name = re.sub(r" ?\(\d+\)(?=\.pkl$)", "", name)
        if name in MANO_FILES:
            (mano_dir / name).write_bytes(data)
        else:
            print(f"Ignorato {name}: servono {' e '.join(MANO_FILES)}")


class _ChumpyStub:
    def __setstate__(self, state):
        self.state = state


class _NoChumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def _strip_chumpy(pkl):
    """Riscrive il file MANO senza oggetti chumpy, cosi' si legge senza installare chumpy.

    chumpy non funziona con numpy >= 1.24 (Colab). Nel file ufficiale l'unico oggetto chumpy
    e' `shapedirs`: una selezione (Select) delle prime 10 delle 20 direzioni di forma di un array.
    """
    with open(pkl, "rb") as f:
        data = _NoChumpyUnpickler(f, encoding="latin1").load()
    changed = False
    for key, value in data.items():
        if isinstance(value, _ChumpyStub):
            if key != "shapedirs":
                raise ValueError(f"{pkl}: oggetto chumpy inatteso in {key!r}")
            sel = value.state
            full = sel["a"].state["x"]
            data[key] = full.ravel()[sel["idxs"]].reshape(sel["preferred_shape"])
            changed = True
    if changed:
        with open(pkl, "wb") as f:
            pickle.dump(data, f)
        print(f"{pkl.name}: rimossi gli oggetti chumpy")


def setup_mano(dest="third_party/mano", mano=None, install=True):
    """Prepara i soli file MANO, senza HaMeR: servono gia' nella Parte 1 per l'oggetto attivo.

    mano: come in setup_hamer. Ritorna la cartella, da passare a make_datasets e a setup_hamer.
    """
    dest = Path(dest).resolve()
    if install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "smplx==0.1.28"], check=True)
    if mano is not None and not all((dest / name).exists() for name in MANO_FILES):
        _upload_mano(dest) if mano == "upload" else _copy_mano(mano, dest)
    missing = [name for name in MANO_FILES if not (dest / name).exists()]
    if missing:
        raise FileNotFoundError(f"Mancano {missing} in {dest}: sono in mano_v1_2.zip ({MANO_SITE})")
    for name in MANO_FILES:
        _strip_chumpy(dest / name)
    return dest


def setup_hamer(dest="third_party/hamer", install=True, mano=None):
    """Clona HaMeR, installa le dipendenze, scarica il checkpoint e prepara MANO.

    mano: da dove prendere i modelli MANO (https://mano.is.tue.mpg.de), se non sono gia' pronti:
          "upload" (Colab: si caricano MANO_RIGHT.pkl e MANO_LEFT.pkl dal browser),
          mano_v1_2.zip, o una cartella che contiene i .pkl.
          MANO_RIGHT.pkl serve a HaMeR; MANO_LEFT.pkl alla mesh di riferimento delle mani sinistre.
    Ritorna il percorso del checkpoint, da passare a load_hamer.
    """
    dest = Path(dest).resolve()
    if not (dest / "setup.py").exists():
        # senza --recursive: il submodule ViTPose serve solo alla demo
        subprocess.run(["git", "clone", "-q", REPO, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", COMMIT], check=True)
    if install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPS], check=True)

    data_dir = dest / "_DATA"
    ok = data_dir / ".checkpoint.ok"  # evita di scambiare un'estrazione interrotta per completa
    if ok.exists():
        print("checkpoint: gia' presente")
    else:
        _download_checkpoint(data_dir)
        ok.touch()

    # Niente `pip install -e`: su Colab il pacchetto si vedrebbe solo dopo il riavvio.
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    # renderer.py forza EGL, che esiste su Linux ma non su Windows
    if sys.platform == "win32":
        os.environ.setdefault("PYOPENGL_PLATFORM", "")
    # HaMeR cerca _DATA relativo alla cartella corrente: lo rendiamo assoluto.
    import hamer.configs
    hamer.configs.CACHE_DIR_HAMER = str(data_dir)

    mano_dir = data_dir / "data" / "mano"
    if mano is not None and not all((mano_dir / name).exists() for name in MANO_FILES):
        if mano == "upload":
            _upload_mano(mano_dir)
        else:
            _copy_mano(mano, mano_dir)
    for pkl in sorted(mano_dir.glob("MANO_*.pkl")):
        _strip_chumpy(pkl)
    if not (mano_dir / "MANO_RIGHT.pkl").exists():
        raise FileNotFoundError(
            f"Manca {mano_dir / 'MANO_RIGHT.pkl'}: scarica mano_v1_2.zip da {MANO_SITE} "
            f"(serve la registrazione) e passalo come `mano`, o su Colab usa mano='upload'.")
    if not (mano_dir / "MANO_LEFT.pkl").exists():
        print("ATTENZIONE: manca MANO_LEFT.pkl. HaMeR funziona lo stesso, ma senza non si ricava "
              "la mesh di riferimento delle mani sinistre di DexYCB (MPVPE, PAV, RRV, AUCV).")
    return data_dir / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"


def load_hamer(checkpoint, device="cpu"):
    """Come hamer.models.load_hamer, ma senza il renderer di HaMeR.

    Il renderer di HaMeR (pyrender) serve solo per le immagini di debug durante il training
    e richiede OpenGL, che su Windows non c'e'; le nostre visualizzazioni le facciamo a parte.
    Va chiamata dopo setup_hamer. Ritorna (modello in eval, config).
    """
    from hamer.configs import get_config
    from hamer.models import HAMER

    checkpoint = Path(checkpoint)
    cfg = get_config(str(checkpoint.parent.parent / "model_config.yaml"), update_cachedir=True)
    # stesse correzioni di hamer.models.load_hamer
    cfg.defrost()
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)  # pesi ViTPose: servono solo al training da zero
    cfg.freeze()

    model = HAMER.load_from_checkpoint(str(checkpoint), strict=False, cfg=cfg,
                                       init_renderer=False, map_location=device)
    return model.to(device).eval(), cfg


if __name__ == "__main__":
    print(setup_hamer(*sys.argv[1:2], mano=sys.argv[2] if len(sys.argv) > 2 else None))
