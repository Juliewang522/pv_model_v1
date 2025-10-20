import pandas as pd
import numpy as np

mapping_2 = {
    "6T2559050609": 0,
    "6T2559050616": 1,
    "ES2530190098": 2,
    "ES2550147530": 3,
    "ES2550147561": 4,
    "GR2549064221": 5,
    "GR2549064254": 6,
    "GR2549064272": 7,
    "GR2549064278": 8,
    "GR2549064280": 9,
    "GR2549064281": 10,
    "GR2549064283": 11,
    "GR2549064288": 12
}

mapping_3 = {
    "GR24C9052308": 0,
    "GR24C9052206": 1,
    "GR24C9052296": 2,
    "GR24C9052323": 3,
    "GR24C9052197": 4,
    "GR24C9052270": 5,
    "GR24C9052317": 6,
    "GR24C9052328": 7,
    "GR24C9052205": 8,
    "GR24C9052324": 9,
    "GR24C9052301": 10,
    "GR24C9052265": 11,
    "GR24C9052224": 12,
    "GR24C9052329": 13
}

mapping_4 = {
    "ES2540029169": 0,
    "GR2549032153": 1,
    "6T2549037566": 2,
    "ES2540028834": 3,
    "6T2549037573": 4,
    "ES2540097345": 5,
    "ES2540027303": 6,
    "ES2540043352": 7,
    "ES2540028841": 8,
    "ES2540097358": 9,
    "ES2540097367": 10,
    "ES2540097354": 11,
    "GR2549032171": 12
}

# 5电站映射
mapping_5 = {
    "ES2530073550": 0,
    "ES2530073554": 1,
    "ES2540028715": 2,
    "ES2540028725": 3,
    "ES2540028727": 4,
    "ES2540028762": 5,
    "ES2540096963": 6,
    "GR2549064166": 7,
    "GR2549064175": 8
}

# 惠州电站映射
mapping_huizhou= {
    "30090549A00248H06969": 0,
    "30081527C002G001A01253H26763": 1,
    "30081527C002G001A01253H26771": 2,
    "30081527C002G001A01253H10655": 3,
    "30100205F00253H36034": 4,
    "30081661AC002A01254H41684": 5,
    "30081661AC002A01254H41526": 6,
    "30081661AC002A01254H41685": 7,
    "30081661AC002A01254H41571": 8,
    "30081661AC002A01254H41678": 9,
    "30081661AC002A01254H41596": 10,
    "30081661AC002A01254H41557": 11,
    "30081527C002G001A01253H26774": 12,
    "30100205F00253H36009": 13
}
DEFAULT_MAPPINGS = {
    1941310480876609537: mapping_2,
    1923271358890020865: mapping_3,  # ← 你自己的 station_id 替换到这里
    1941310656240459778: mapping_4,
    1941310812125962241: mapping_5,
    1: mapping_huizhou
}

def inverter_features(codes, station_id):
    """
    将逆变器型号字符串映射为连续数值特征，范围 [-0.5, 0.5]。

    Parameters: model_codes --> array-like (N,)
                逆变器型号字符串，例如 ['NKETCJF0EC', 'NKETCJF0M0', ...]
    Returns:    feats --> ndarray, shape (N, 1)

    """
    sta_mappings = DEFAULT_MAPPINGS
    if station_id not in sta_mappings:
        raise KeyError(f"未找到 station_id={station_id} 的逆变器映射，可在 DEFAULT_MAPPINGS 中补充。")

    mapping = dict(sta_mappings[station_id])  # 拷贝，避免就地修改原表

    n_class = len(mapping)           # = 6

    # 使用 map() 映射代码，并检查是否有未映射的值
    inv_id = pd.Series(codes).map(mapping)

    # 检查是否有未映射的值
    if inv_id.isna().any():
        missing_codes = codes[inv_id.isna()]
        raise ValueError(f"以下逆变器型号未在映射表中找到: {missing_codes}")

    feats = inv_id.to_numpy().astype(int)
    feats = feats / (n_class - 1) - 0.5  # 连续归一化 (-0.5 ~ 0.5)
    return feats.reshape(-1, 1)  # (N,1)
