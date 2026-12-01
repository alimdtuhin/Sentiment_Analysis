import argparse
import json
import zipfile
from pathlib import Path

from .common import NAMES, ROOT, sha
from .verify import verify


def package(run):
    verify(run)
    paths = [run/"models"/f"{n}_model.h5" for n in NAMES]
    paths += [run/s for s in ["tokenizer.pkl","manifest.json","preprocessing.json","reports/metrics.json","reports/curves.png","reports/confusion.png"]]
    config = ROOT/"configs"/(run.parent.name+".yaml")
    target = run/"inference.zip"
    with zipfile.ZipFile(target.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as archive:
        files = {str(p.relative_to(run)):p for p in paths}
        files["config.yaml"]=config
        for name,path in files.items():
            archive.write(path,name)
        archive.writestr("SHA256.json",json.dumps({n:sha(p) for n,p in files.items()},indent=2))
    target.with_suffix(".tmp").replace(target)
    with zipfile.ZipFile(run/"checkpoint-backup.tmp","w") as archive:
        for p in [run/"manifest.json",*sorted((run/"checkpoints").rglob("*"))]:
            if p.is_file() and p.name!="lock":
                archive.write(p,p.relative_to(run))
    (run/"checkpoint-backup.tmp").replace(run/"checkpoint-backup.zip")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    package(parser.parse_args().run)
