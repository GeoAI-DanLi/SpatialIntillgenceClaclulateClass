"""把 UCI Beijing Multi-Site Air Quality Data (PRSA) 整理成可直接练习的 CSV。

数据来源：https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
原始文件：PRSA2017_Data_20130301-20170228.zip
          内含 12 个监测站，每站 35064 行（2013-03-01 ~ 2017-02-28 逐小时），
          共 420768 行，18 列（No, year, month, day, hour, 6 种污染物, 5 个气象量, wd, station）。

输出（默认 data/external/air_quality/）：
    beijing_air_hourly_all.csv          全部 12 站 420768 行（含 datetime），做时序/探索用
    beijing_air_aotizhongxin_model.csv  单站 34139 行，**回归练习**（目标 PM2.5）
    beijing_air_aqi_from_weather.csv    单站 34139 行，**分类练习**（目标 AQI 等级，仅气象特征）

用法：
    python scripts/prepare_air_quality.py
    python scripts/prepare_air_quality.py --zip "D:/.../beijing+multi+site+air+quality.zip"
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path(r"D:\Recent\Recent2023\beijing+multi+site+air+quality+data.zip")
DEFAULT_OUT = ROOT / "data" / "external" / "air_quality"

FOCUS_STATION = "Aotizhongxin"  # 城区站，样本最全、缺测最少之一
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]
TIME_COLS = ["month", "day", "hour", "dayofweek"]

# 国标 HJ 633-2012：PM2.5 24h 均值浓度分指数断点
PM25_BREAKS = [0, 35, 75, 115, 150, 250, 350, 500]
AQI_LEVEL_NAME = {
    1: "优", 2: "良", 3: "轻度污染", 4: "中度污染", 5: "重度污染", 6: "严重污染",
}


def _read_zip(path: Path) -> dict[str, pd.DataFrame]:
    """外层 zip 里套着内层 zip，逐层取出 12 个站点 CSV。"""
    with zipfile.ZipFile(path) as outer:
        inner_name = next(
            (n for n in outer.namelist() if n.lower().endswith(".zip")), None
        )
        if inner_name is None:  # 已是解压目录形式
            raise SystemExit(f"{path} 里没有内层 zip，请改用 --zip 指向 PRSA 数据 zip")
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))

    frames: dict[str, pd.DataFrame] = {}
    for name in inner.namelist():
        if not name.lower().endswith(".csv"):
            continue
        df = pd.read_csv(io.BytesIO(inner.read(name)))
        df = df.rename(columns={"wd": "wd", "WSPM": "WSPM"})
        station = str(df["station"].iloc[0])
        df["datetime"] = pd.to_datetime(
            df[["year", "month", "day", "hour"]].astype(int), errors="coerce"
        )
        frames[station] = df
    if not frames:
        raise SystemExit("内层 zip 里没有找到任何站点 CSV")
    return frames


def aqi_level(pm25: pd.Series) -> pd.Series:
    """PM2.5 浓度 -> 6 档空气质量等级（1 优 … 6 严重污染）。

    按 HJ 633-2012 的 IAQI 分级换算到 PM2.5 浓度：
    优(0-50) / 良(51-100) / 轻度(101-150) / 中度(151-200) / 重度(201-300) / 严重(>300)
    对应浓度断点 35 / 75 / 115 / 150 / 250。
    """
    bins = [-np.inf, 35, 75, 115, 150, 250, np.inf]
    return pd.cut(pm25, bins=bins, labels=[1, 2, 3, 4, 5, 6], right=True).astype("Int64")


def build_all(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = ["datetime", "station", "year", "month", "day", "hour"] + POLLUTANTS + WEATHER
    out = pd.concat([f[cols] for f in frames.values()], ignore_index=True)
    return out.sort_values(["datetime", "station"], kind="stable").reset_index(drop=True)


def build_model(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """回归练习：目标 PM2.5 放在首列（平台默认猜测目标列时首选第一列）。"""
    df = frames[FOCUS_STATION].copy()
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df = df[df["PM2.5"].notna()]  # 目标缺失的行直接去掉；特征缺失保留，留给课堂讲插补
    cols = ["PM2.5"] + ["PM10", "SO2", "NO2", "CO", "O3"] + WEATHER + TIME_COLS
    return df[cols].reset_index(drop=True)


def build_aqi(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """分类练习：只用气象 + 时间预测空气质量等级，刻意不含任何污染物浓度。

    原因：AQI 等级由 PM2.5 浓度直接算出，若把 PM2.5/PM10 当特征就是标签泄漏，
    模型会“作弊”到接近 100% 准确率，学不到东西。
    """
    df = frames[FOCUS_STATION].copy()
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["aqi_level"] = aqi_level(df["PM2.5"])
    df = df[df["aqi_level"].notna()]
    cols = ["aqi_level"] + WEATHER + TIME_COLS
    out = df[cols].copy()
    out["aqi_level"] = out["aqi_level"].astype(int)
    return out.reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Beijing PRSA air quality data to CSVs")
    ap.add_argument("--zip", default=str(DEFAULT_ZIP))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    src = Path(args.zip)
    if not src.exists():
        raise SystemExit(f"找不到原始数据：{src}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = _read_zip(src)
    print(f"站点数: {len(frames)}，单站行数: {sorted({len(f) for f in frames.values()})}")

    allf = build_all(frames)
    allf.to_csv(out_dir / "beijing_air_hourly_all.csv", index=False, encoding="utf-8-sig")

    model = build_model(frames)
    model.to_csv(out_dir / "beijing_air_aotizhongxin_model.csv", index=False, encoding="utf-8-sig")

    aqi = build_aqi(frames)
    aqi.to_csv(out_dir / "beijing_air_aqi_from_weather.csv", index=False, encoding="utf-8-sig")

    print(f"all   : {allf.shape[0]:>7} 行 x {allf.shape[1]:>2} 列")
    print(f"model : {model.shape[0]:>7} 行 x {model.shape[1]:>2} 列  PM2.5 均值 {model['PM2.5'].mean():.1f}")
    print(f"aqi   : {aqi.shape[0]:>7} 行 x {aqi.shape[1]:>2} 列")
    dist = aqi["aqi_level"].value_counts().sort_index()
    for code, cnt in dist.items():
        print(f"   等级 {code} {AQI_LEVEL_NAME[int(code)]:<6} {cnt:>6}  ({cnt / len(aqi):6.2%})")
    print(f"输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
