"""Roda o pipeline inteiro e grava results/run_manifest.json (parâmetros, versões e tempos).

Atenção: sobrescreve results/.

Uso: python run_all.py                  (tudo)
     python run_all.py --from s03       (a partir de uma etapa)
     python run_all.py --only make_figures
"""
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

STEPS = ["s01_preprocess", "s02_projection", "s03_analysis", "s04_spreading", "s05_robustness",
         "make_figures"]
PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "igraph", "leidenalg", "matplotlib", "adjustText",
            "certifi"]


def selectSteps(args):
    if "--only" in args:
        wanted = args[args.index("--only") + 1:]
        return [s for s in STEPS if any(s.startswith(w) for w in wanted)]
    if "--from" in args:
        first = args[args.index("--from") + 1]
        startAt = next(i for i, s in enumerate(STEPS) if s.startswith(first))
        return STEPS[startAt:]
    return STEPS


if __name__ == "__main__":
    srcDir = Path(__file__).resolve().parent
    sys.path.insert(0, str(srcDir))
    import config

    config.ensureDirs()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0")
    timings = {}
    # cada etapa roda num processo separado (o s03 usa multiprocessing)
    for step in selectSteps(sys.argv[1:]):
        start = time.time()
        print(f"===== {step} =====", flush=True)
        subprocess.run([sys.executable, "-u", f"{step}.py"], cwd=srcDir, check=True, env=env)
        timings[step] = round(time.time() - start, 1)
        print(f"===== {step}: {timings[step]:.0f}s =====", flush=True)

    manifestPath = config.RESULTS / "run_manifest.json"
    manifest = json.loads(manifestPath.read_text(encoding="utf-8")) if manifestPath.exists() else {}
    parameters = {k: getattr(config, k) for k in dir(config)
                  if k.isupper() and isinstance(getattr(config, k), (int, float, list, tuple, dict))}
    manifest.update({
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {p: version(p) for p in PACKAGES},
        "parameters": parameters,
        "step_seconds": {**manifest.get("step_seconds", {}), **timings},
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    manifestPath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
