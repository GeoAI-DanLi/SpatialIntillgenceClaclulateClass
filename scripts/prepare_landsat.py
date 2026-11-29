"""把 UCI Statlog (Landsat Satellite) 原始数据转换成可直接使用的 CSV。

数据来源：https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite
原始文件 sat.trn / sat.tst 每行 37 个以空白分隔的整数：
前 36 个是 3x3 邻域内 9 个像素 x 4 个光谱波段的灰度值（0-255），
最后 1 个是中心像素的地物类别编码（1,2,3,4,5,7，没有 6）。

输出（默认 data/external/landsat/）：
    landsat_satellite.csv        全部 6435 行（先 train 后 test），带表头
    landsat_satellite_train.csv  官方训练集 4435 行
    landsat_satellite_test.csv   官方测试集 2000 行

用法：
    python scripts/prepare_landsat.py
    python scripts/prepare_landsat.py --zip "D:/.../statlog+landsat+satellite.zip"
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path(r"D:\Recent\Recent2023\statlog+landsat+satellite.zip")
DEFAULT_OUT = ROOT / "data" / "external" / "landsat"

N_FEATURES = 36
N_FIELDS = N_FEATURES + 1
FEATURE_COLS = [f"x{i}" for i in range(1, N_FEATURES + 1)]
TARGET_COL = "class"

CLASS_NAMES = {
    1: "red soil",
    2: "cotton crop",
    3: "grey soil",
    4: "damp grey soil",
    5: "soil with vegetation stubble",
    6: "mixture class",
    7: "very damp grey soil",
}


def read_split(text: str, name: str) -> pd.DataFrame:
    """解析一个空格分隔的分支文件，返回 DataFrame。"""
    rows: list[list[int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != N_FIELDS:
            raise SystemExit(f"{name} 第 {lineno} 行有 {len(parts)} 个字段，应为 {N_FIELDS}")
        rows.append([int(p) for p in parts])

    df = pd.DataFrame(rows, columns=FEATURE_COLS + [TARGET_COL])
    bad = df.isna().any(axis=1)
    if bad.any():
        raise SystemExit(f"{name} 存在无法解析为整数的值（第 {int(bad.idxmax()) + 1} 行起）")
    lo, hi = df[FEATURE_COLS].to_numpy().min(), df[FEATURE_COLS].to_numpy().max()
    if lo < 0 or hi > 255:
        raise SystemExit(f"{name} 特征取值越界：[{lo}, {hi}]，应落在 0-255")
    return df


def load_frames(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从 zip 或解压目录读取 train / test。"""
    if source.is_dir():
        return (
            read_split((source / "sat.trn").read_text(encoding="latin-1"), "sat.trn"),
            read_split((source / "sat.tst").read_text(encoding="latin-1"), "sat.tst"),
        )
    with zipfile.ZipFile(source) as zf:
        names = {Path(n).name.lower(): n for n in zf.namelist()}
        trn = read_split(zf.read(names["sat.trn"]).decode("latin-1"), "sat.trn")
        tst = read_split(zf.read(names["sat.tst"]).decode("latin-1"), "sat.tst")
    return trn, tst


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Statlog Landsat Satellite to CSV")
    ap.add_argument("--zip", default=str(DEFAULT_ZIP), help="原始 zip 路径，或已解压的目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    args = ap.parse_args()

    source = Path(args.zip)
    if not source.exists():
        raise SystemExit(f"找不到原始数据：{source}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_frames(source)
    merged = pd.concat([train, test], ignore_index=True)

    # utf-8-sig：Excel 直接双击打开中文列名不乱码
    merged.to_csv(out_dir / "landsat_satellite.csv", index=False, encoding="utf-8-sig")
    train.to_csv(out_dir / "landsat_satellite_train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(out_dir / "landsat_satellite_test.csv", index=False, encoding="utf-8-sig")

    print(f"train : {train.shape[0]:>5} 行  test : {test.shape[0]:>5} 行  merged : {merged.shape[0]:>5} 行")
    print(f"列    : {len(merged.columns)}（{N_FEATURES} 特征 + 1 标签），取值 0-255，无缺失")
    dist = merged[TARGET_COL].value_counts().sort_index()
    print("类别分布（合并）：")
    for code, cnt in dist.items():
        print(f"  {code}  {CLASS_NAMES.get(int(code), '?'):<28} {cnt:>5}  ({cnt / len(merged):6.2%})")
    print(f"重复行: {int(merged.duplicated().sum())}")
    print(f"输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
