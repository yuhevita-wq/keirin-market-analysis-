"""Fetch public archives at audited commits without loading unrelated Git files."""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess

SOURCES = {
    "F1":("c959979c79cdd56766dd769d5df99c6ff92306f6", (2025,2026)),
    "F2":("09e1005a38cc9bd2bd7a62d3b4314f76f0a140d3", (2025,2026)),
    "G3":("a589d9597f93e1f8e47ae891303a7b2d8daa1fd5", (2022,2023,2024,2025,2026)),
}

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--destination",required=True,type=Path)
    cli.add_argument("--g12",required=True,type=Path)
    args=cli.parse_args()
    for repo,(ref,years) in SOURCES.items():
        for year in years:
            basename=f"{repo.lower()}_{year}.sqlite"
            path=args.destination/(basename+".gz")
            url=f"https://raw.githubusercontent.com/yuhevita-wq/{repo}/{ref}/data/ready/{basename}.gz"
            print(f"FETCH {repo}/{ref}: {basename}",flush=True)
            subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","3",
                            "--max-time","300","--output",str(path),url],check=True)
            with gzip.open(path,"rb") as src, (args.destination/basename).open("wb") as dst:
                shutil.copyfileobj(src,dst)
            path.unlink()
    for year in range(2021,2026):
        suffix="-corrected" if year==2021 else ""
        shutil.copyfile(args.g12/f"g1-g2-{year}-non-girls{suffix}.zip",args.destination/f"g12_{year}.zip")
