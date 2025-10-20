import psycopg2
import pandas as pd

# 1. 连接数据库
conn = psycopg2.connect(
    host="192.168.0.194",   # 数据库地址
    port="5432",            # 端口
    dbname="ems",           # 数据库名
    user="LNP",             # 用户名
    password="lnp@timescaledb"  # 密码
)

attribute_huizhou = {
    "co2": "co2",
    "dc_total_p": "dc_total_p",
    "eac_today": "eac_today",
    "eff": "eff",
    "fac": "fac",
    "pac": "pac",
    "pf": "pf",
    "rac": "rac",
    "temp": "temp"
}

attribute_fengshun = {
    "co2": "co2",
    "dc_total_p": "dc_total_p",
    "eac_today": "eac_today",
    "eff": "eff",
    "fac": "fac",
    "grid_i_a": "grid_i_a",
    "grid_i_c": "grid_i_c",
    "grid_i_b": "grid_i_b",
    "grid_u_a": "grid_u_a",
    "grid_u_ab": "grid_u_ab",
    "grid_u_b": "grid_u_b",
    "grid_u_bc": "grid_u_bc",
    "grid_u_c": "grid_u_c",
    "grid_u_ca": "grid_u_ca",
    "pac": "pac",
    "pf": "pf",
    "rac": "rac",
    "temp": "temp"
}

ATTR_MAPPINGS = {
    1: attribute_huizhou,   # station_id = 1 （惠州）
    "default": attribute_fengshun     # 其他电站默认
}

def fetch_pgsql_data(limit_num, id, sncode) :
    attr_map = ATTR_MAPPINGS.get(id, ATTR_MAPPINGS["default"])
    attributes = ",".join([f"'{a}'" for a in attr_map.keys()])
    attr_sql = ",\n".join(
        [f"AVG(val) FILTER (WHERE attribute='{db_attr}') AS {alias}"
         for db_attr, alias in attr_map.items()]
    )

    # 获取指定逆变器的光伏特征
    sql_inv = f"""
    SELECT *
    FROM (  
        WITH base AS (
            SELECT
                date_bin ( '15 minutes', tm.report_time, TIMESTAMP '2025-01-01' ) AS time_stamp,
                tm.sncode AS inverter_code,
                s."name",
                tm.attribute,
                COALESCE(NULLIF(tm.value,''),'0')::numeric AS val
            FROM iot.pvs_inv_tm tm
            LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
            LEFT JOIN pvs.solar_station s ON s.id = i.station_id
            WHERE tm.report_time >= NOW() - INTERVAL '8 days' 
              AND s."id" = {id}
              AND tm."sncode" = '{sncode}'
              AND tm.attribute IN ({attributes})
        )
        SELECT
          time_stamp,
          inverter_code,
          {attr_sql}
        FROM base
        GROUP BY time_stamp, inverter_code
        ORDER BY time_stamp DESC
        LIMIT {limit_num}
    ) sub
    ORDER BY time_stamp ASC;
    """

    limit_num = limit_num + 100 # 解决时差问题

    if id != 1:
        # 通过所有逆变器计算电站总功率
        sql_sta = f""" 
        SELECT *
        FROM (
            with base AS(
                SELECT
                  tm.report_time,
                  round(SUM( NULLIF(tm.value,'')::numeric), 2) AS pac_sum
                FROM
                  iot.pvs_inv_tm tm
                  LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
                  LEFT JOIN pvs.solar_station s ON s.id = i.station_id
                WHERE tm.report_time >= NOW() - INTERVAL '8 days'  
                      AND s."id" = {id}
                      AND tm.attribute ='pac'
                      AND tm.sncode <> '1024A6635644'
                GROUP BY tm.report_time
            )
            SELECT
                date_bin ('15 minutes', report_time, TIMESTAMP '2025-01-01') AS time_stamp,
                ROUND(AVG(pac_sum), 2) AS pac_y
            FROM base
            GROUP BY time_stamp
            ORDER BY time_stamp DESC
            LIMIT {limit_num}
        ) sub
        ORDER BY time_stamp ASC;
        """

        # 电站当前时刻的累计发电量
        sql_eac = f"""
        SELECT
          tm.report_time,
          round(SUM(tm.value::numeric), 2) AS eac_sum
        FROM
          iot.pvs_inv_tm tm
          LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
          LEFT JOIN pvs.solar_station s ON s.id = i.station_id
        WHERE tm.report_time >= NOW() - INTERVAL '8 days' 
              AND s."id" = {id}
              AND tm.attribute ='eac_today'
              AND tm.sncode <> '1024A6635644'
        GROUP BY tm.report_time
        ORDER BY tm.report_time DESC
        LIMIT 1
        """

    else :
       sql_sta = f"""
       SELECT *
       FROM ( 
           WITH base AS ( 
               SELECT
                 tm.report_time,
                 tm.sncode              AS inverter_code, 
                 COALESCE(NULLIF(tm.value, ''), '0')::numeric   AS val
               FROM
                 iot.pvs_inv_tm tm
                 LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
                 LEFT JOIN pvs.solar_station s ON s.id = i.station_id
               WHERE tm.report_time >= NOW() - INTERVAL '8 days' 
                     AND s."id" = '1'
                     AND tm.attribute ='pac'
           ),
           per_inv_15m AS (                  -- 2) 先按【逆变器 + 15min窗口】取均值
               SELECT
                   date_bin('15 minutes', report_time, TIMESTAMP '2025-01-01') AS ts_15m,
                   inverter_code,
                   AVG(val) AS inv_avg_15m
               FROM base
               GROUP BY ts_15m, inverter_code
           ),
           sum_15m AS (                      -- 3) 再把各逆变器均值相加
               SELECT
                   ts_15m AS time_stamp,
                   ROUND(SUM(inv_avg_15m), 2) AS pac_y
               FROM per_inv_15m
               GROUP BY ts_15m
           )
           SELECT *
           FROM sum_15m
           ORDER BY time_stamp DESC
           LIMIT {limit_num}
       ) sub
       ORDER BY time_stamp ASC;
       """

       sql_eac = f"""
       WITH latest_per_inv AS (
           SELECT DISTINCT ON (tm.sncode) -- ① 针对每个 sncode 只保留一行
               tm.report_time,
               COALESCE (NULLIF (tm.value, ''), '0'):: numeric AS val
           FROM iot.pvs_inv_tm tm
               LEFT JOIN pvs.solar_inverter i ON tm.sncode = i.inverter_code
               LEFT JOIN pvs.solar_station s ON s.id = i.station_id
           WHERE tm.attribute = 'eac_today'
             AND s."id" = '1'-- 发电量属性（若库里叫别的，改这里）
             AND tm.report_time >= NOW() - INTERVAL '1 hours'
       )
       SELECT round(SUM(val::numeric), 2) AS eac_sum
       FROM latest_per_inv 
       """

    print("waiting for eac_data")
    eac = pd.read_sql(sql_eac, conn)
    t0_energy = eac["eac_sum"].iloc[0]

    print("waiting for inv/sta data")
    inv = pd.read_sql(sql_inv, conn)
    sta = pd.read_sql(sql_sta, conn)
    print("finished")
    merged = pd.merge(inv, sta, on='time_stamp', how='left', validate='one_to_one')
    merged.rename(columns={"time_stamp": "date"}, inplace=True)

    return merged, t0_energy

