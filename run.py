import argparse
import torch
import datetime
import time
from types import SimpleNamespace
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.pgsql import reset_forecast_table
import traceback

STATIONS = [
    {"name": "立能派2号厂房光伏发电站", "latitude": 23.67, "longitude": 116.16, "station_id": 1941310480876609537,
     "inv_sncodes": "6T2559050609", "enc_in": 35, "dec_in": 35, "met_start_idx": 20, "met_end_idx": 34},
    {"name": "立能派3号厂房光伏发电站", "latitude": 23.69, "longitude": 116.16, "station_id": 1923271358890020865,
     "inv_sncodes": "GR24C9052308", "enc_in": 35, "dec_in": 35, "met_start_idx": 20, "met_end_idx": 34},
    {"name": "立能派4号厂房光伏发电站", "latitude": 23.69, "longitude": 116.16, "station_id": 1941310656240459778,
     "inv_sncodes": "ES2540029169", "enc_in": 35, "dec_in": 35, "met_start_idx": 20, "met_end_idx": 34},
    {"name": "立能派5号厂房光伏发电站", "latitude": 23.68, "longitude": 116.18, "station_id": 1941310812125962241,
     "inv_sncodes": "ES2530073550", "enc_in": 35, "dec_in": 35, "met_start_idx": 20, "met_end_idx": 34},
    {"name": "惠州泽鑫新能源科技有限公司光伏发电项目", "latitude": 22.96, "longitude": 114.45, "station_id": 1,
     "inv_sncodes": "30090549A00248H06969", "enc_in": 26, "dec_in": 26, "met_start_idx": 11, "met_end_idx": 25},

]


def build_args(base_args, station_cfg):
    """把 station 配置合并进 args"""
    args = SimpleNamespace(**vars(base_args))
    args.enc_in = station_cfg["enc_in"]
    args.dec_in = station_cfg["dec_in"]
    args.met_start_idx = station_cfg["met_start_idx"]
    args.met_end_idx = station_cfg["met_end_idx"]

    args.station_name = station_cfg["name"]
    args.latitude = station_cfg["latitude"]
    args.longitude = station_cfg["longitude"]
    args.station_id = station_cfg.get("station_id")
    args.inv_sncodes = station_cfg.get("inv_sncodes")
    return args


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Transformer')
    parser.add_argument('--model', type=str, default='Transformer')
    parser.add_argument('--data', type=str, default='SolarPred')
    parser.add_argument('--target', type=str, default='pac')  # 设置你要预测的特征名

    parser.add_argument('--c_out', type=int, default=3)
    parser.add_argument('--activation', type=str, default='relu')
    parser.add_argument('--freq', type=str, default='t', help='freq for time features encoding')

    parser.add_argument('--seq_len', type=int, default=156)
    parser.add_argument('--label_len', type=int, default=52)
    parser.add_argument('--pred_len', type=int, default=52)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--inverse', action='store_true', default=True)
    parser.add_argument('--with_meteo', default=True)
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    args = parser.parse_args()
    #reset_forecast_table()

    # 初始化所有电站的exp对象
    exps = []
    for station_cfg in STATIONS:
        station_args = build_args(args, station_cfg)
        setting = '{}_{}_sl{}_ll{}_pl{}'.format(
            station_args.station_name,
            station_args.model,
            station_args.seq_len,
            station_args.label_len,
            station_args.pred_len
        )

        exp = Exp_Long_Term_Forecast(station_args)
        exp.load_model(setting)  # 预先加载模型
        exps.append((setting, exp)) # 保存加载好的模型环境


    # 常驻循环/定时调度
    while True:
        start = datetime.datetime.now()
        print(f"[{start}] 开始批量预测...")

        for setting, exp in exps:
            try:
                print(f"[{datetime.datetime.now()}] 预测 {setting}")
                exp.predict(setting)
            except Exception as e:
                print(f"[{datetime.datetime.now()}] 预测异常：{e}\n{traceback.format_exc()}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[{datetime.datetime.now()}] 本轮预测完成，等待下一周期...")
        time = 60 * 60 * 8
        time.sleep(time)


