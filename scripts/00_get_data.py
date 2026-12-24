"""M5 데이터와 대회 상위 팀 제출물을 받는다.

M5 원본은 Kaggle 'M5 Forecasting - Accuracy' 대회 데이터다.
여기서는 같은 파일을 묶어 둔 공개 저장소(github.com/Nixtla/m5-forecasts)에서 받는다.
  - datasets/m5.zip : 판매량, 달력, 가격, 가중치 (약 50MB)
  - forecasts/0001 YJ_STU.zip 등 : 대회 상위 팀의 최종 제출 예측
"""
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Nixtla/m5-forecasts"
TOP = ["0001 YJ_STU", "0002 Matthias", "0003 mf"]


def main():
    tmp = ROOT / "data" / "_m5_repo"
    if not tmp.exists():
        # 저장소 전체(상위 50팀 제출물, 약 600MB) 대신 필요한 파일만 받는다
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "--no-cone", "/datasets/m5.zip",
                        *[f"/forecasts/{n}.zip" for n in TOP]], check=True)
    raw = ROOT / "data" / "m5"
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp / "datasets" / "m5.zip") as z:
        z.extractall(raw)
    sub = ROOT / "data" / "submissions"
    sub.mkdir(parents=True, exist_ok=True)
    for name in TOP:
        (sub / f"{name}.zip").write_bytes((tmp / "forecasts" / f"{name}.zip").read_bytes())
    print("완료:", sorted(p.name for p in raw.iterdir()))


if __name__ == "__main__":
    sys.exit(main())
