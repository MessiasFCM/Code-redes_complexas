"""Baixa o MovieLens 25M para data/raw/ e confere o MD5."""
import hashlib
import shutil
import ssl
import sys
import urllib.request
import zipfile

import certifi

from config import ROOT

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MD5 = "6b51fb2759a8657d3bfcbfc42b592ada"


def md5Of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    outDir = ROOT / "data" / "raw"
    outDir.mkdir(parents=True, exist_ok=True)
    zipPath = outDir / "ml-25m.zip"
    if not zipPath.exists():
        partial = zipPath.with_suffix(".zip.part")
        # certifi: o Windows às vezes não tem o certificado raiz do servidor
        context = ssl.create_default_context(cafile=certifi.where())
        try:
            with urllib.request.urlopen(URL, context=context) as response, open(partial, "wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
        except BaseException:
            partial.unlink(missing_ok=True)   # não deixa download pela metade
            raise
        partial.rename(zipPath)
    checksum = md5Of(zipPath)
    if checksum != MD5:
        zipPath.unlink()
        sys.exit(f"MD5 não confere ({checksum} != {MD5}); arquivo removido, rode de novo.")
    with zipfile.ZipFile(zipPath) as archive:
        archive.extractall(outDir)
    print("ok:", outDir / "ml-25m")
