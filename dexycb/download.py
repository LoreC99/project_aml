"""Scarica DexYCB (soggetto 01), calibration e models. Uso: python -m dexycb.download <cartella>"""
import subprocess
import sys
import tarfile
from pathlib import Path

# ID Google Drive presi da https://dex-ycb.github.io/
SUBJECT_ID = "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk"      # 12 GB
CALIBRATION_ID = "1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ"  # 16 KB
MODELS_ID = "1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM"       # 1.4 GB


def _fetch(file_id, dest):
    import gdown
    if gdown.download(id=file_id, output=str(dest)) is None:
        raise RuntimeError(f"Download fallito: https://drive.google.com/file/d/{file_id}")


def download_all(root, subject=True):
    """Scarica ed estrae sotto `root` solo cio' che manca."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    # Un marcatore .ok evita di scambiare un'estrazione interrotta per completa.
    def step(name, file_id, extract):
        ok = root / f".{name}.ok"
        if ok.exists():
            print(f"{name}: gia' presente")
            return
        archive = root / f"{name}.tar.gz"
        _fetch(file_id, archive)
        extract(archive)
        archive.unlink()
        ok.touch()

    def extract_all(archive):
        subprocess.run(["tar", "-xzf", archive.name], cwd=root, check=True)

    def extract_meshes(archive):  # solo le mesh usate, non texture e sdf
        with tarfile.open(archive) as t:
            for m in t:
                if m.name.endswith("/textured_simple.obj"):
                    t.extract(m, root, filter="data")

    step("calibration", CALIBRATION_ID, extract_all)
    step("models", MODELS_ID, extract_meshes)
    if subject:
        step("subject-01", SUBJECT_ID, extract_all)


if __name__ == "__main__":
    download_all(sys.argv[1])
