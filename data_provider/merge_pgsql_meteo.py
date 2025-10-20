import pandas as pd
from data_provider.pgsql_data import fetch_pgsql_data
from data_provider.meteo_data import fetch_openmeteo_data
from typing import Optional, List
from utils.preddate import generate_pred_dates

def _ordered_columns(
    date_col: str,
    inverter_col: str,
    influx_df: pd.DataFrame,
    meteo_df: pd.DataFrame,
    target_col: str = "eac_today", #eacToday
) -> List[str]:
    """Return columns in the requested order."""
    influx_other = [c for c in influx_df.columns if c not in {date_col, inverter_col, target_col}]
    meteo_cols = [c for c in meteo_df.columns if c != date_col]
    return [date_col, inverter_col, *influx_other, *meteo_cols, target_col]


def pad_influx_by_inverter(influx_df: pd.DataFrame,
                           pred_len: int) -> pd.DataFrame:
    """
    对 influx_df 按 inverter_code 补齐未来 pred_len 个时间戳，
    新增行数值全部为 0，最后返回拼接后的 DataFrame。
    ----------
    influx_df  必须至少有 ['date', 'inverter_code'] 两列，其余列视为数值列
    pred_len   需要补齐的步数，与 generate_pred_dates 保持一致
    """

    padded_groups = []

    # 保证 date 列是时间戳类型
    influx_df = influx_df.copy()
    influx_df['date'] = pd.to_datetime(influx_df['date'])

    # 按 inverter 分组
    for inv_id, g in influx_df.groupby('inverter_code', sort=False):
        last_ts = g['date'].iloc[-1]

        # 生成未来时间戳（不包含 last_ts 本身）
        extra_dates = generate_pred_dates(last_ts, pred_len)

        # 构造零填充 DataFrame
        pad_df = pd.DataFrame({
            'date': extra_dates,
            'inverter_code': inv_id,
        })

        # 给其余数值列补 0（保持列顺序）
        num_cols = [c for c in g.columns if c not in ('date', 'inverter_code')]
        for c in num_cols:
            pad_df[c] = 0.0             # 或 np.nan → 后面再填 0

        # 拼接当前组
        padded_groups.append(pd.concat([g, pad_df], axis=0, ignore_index=True))

    # 合并全部逆变器
    padded_df = pd.concat(padded_groups, axis=0, ignore_index=True)
    return padded_df


def merge_pgsql_and_meteo(
    seq_len: int,
    pred_len: int,
    longitude: float,
    latitude: float,
    station_id: int,
    inv_sncodes: str | list[str],
) -> tuple[pd.DataFrame, float]:

    # 获取光伏数据
    pgsql_df, t0_energy = fetch_pgsql_data(limit_num=seq_len, id=station_id, sncode=inv_sncodes)
    pgsql_df = pad_influx_by_inverter(pgsql_df, pred_len=pred_len)

    # 获取气象数据
    meteo_min15, _ = fetch_openmeteo_data(longitude = longitude, latitude = latitude)

    pgsql_df["date"] = pd.to_datetime(pgsql_df["date"]).dt.tz_localize(None)
    meteo_min15["date"] = pd.to_datetime(meteo_min15["date"]).dt.tz_localize(None)

    merged = pd.merge(pgsql_df, meteo_min15, on='date', how='left', validate='one_to_one')

    # 检测 NaN
    if merged.isna().any().any():
        nan_info = merged.isna().sum()
        print("⚠️ 警告: merge 后出现 NaN 值!")
        print("各列 NaN 数量如下:")
        print(nan_info[nan_info > 0])
        raise ValueError("程序暂停：merge 结果含 NaN，请检查数据对齐。")

    cols = {"date", "inverter_code", "pac_y"}
    middle_cols = [c for c in merged.columns if c not in cols]
    ordered_cols = ["date"] + ["inverter_code"] + middle_cols + ["pac_y"]
    merged = merged[ordered_cols]

    return merged, t0_energy

