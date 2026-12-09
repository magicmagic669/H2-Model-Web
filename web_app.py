import streamlit as st
import pulp
import math
import random
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import urllib.request

# 设置网页标题
st.set_page_config(page_title="电-氢协同优化模型", layout="wide")
st.title("⚡ 电-氢系统容量协同优化模型")
st.markdown("拖动左侧的滑动条改变参数，模型会实时计算出最优的电解槽与储氢容量。")

# ==================== 侧边栏：交互参数 ====================
st.sidebar.header("⚙️ 参数控制面板")
curtail_penalty = st.sidebar.slider("弃电惩罚 (元/MWh)", min_value=0, max_value=10000, value=5000, step=500)
elec_invest = st.sidebar.slider("电解槽投资成本 (万元/MW)", min_value=50, max_value=300, value=180, step=10)
elec_invest_per_mw = elec_invest * 10000 

h2_load_flat = st.sidebar.slider("每小时氢气需求 (kg)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)

# 🌟 新增：制氢效率滑动条（范围 0.005 到 0.03，默认 0.02）
elec_eff_pct = st.sidebar.slider("电解效率 (每1000度电产氢量 kg)", min_value=5, max_value=30, value=20, step=1)

# ==================== 模型计算函数 ====================
def run_model(curtail_penalty, elec_invest_per_mw, h2_load_val,elec_eff):
    T = 24
    random.seed(42) 
    wind = [random.uniform(2, 8) for _ in range(T)]
    pv = [max(0, math.sin(math.pi * t / (T - 1)) * 6) for t in range(T)]
    load = [random.uniform(5, 10) for _ in range(T)]
    h2_load = [h2_load_val] * T

    thermal_pmax = 15.0
    thermal_cost = 80.0          
    elec_annual = 0.08 / 8760
    h2_storage_pmax = 2.0    
    h2_invest_per_kg = 3000.0
    h2_annual = 0.08 / 8760

    prob = pulp.LpProblem("Elec_H2_CoOptimization", pulp.LpMinimize)
    p_thermal = [pulp.LpVariable(f"p_th_{t}", lowBound=0, upBound=thermal_pmax) for t in range(T)]
    curtail   = [pulp.LpVariable(f"cur_{t}", lowBound=0) for t in range(T)]
    p_elec    = [pulp.LpVariable(f"p_el_{t}", lowBound=0) for t in range(T)]
    cap_elec  = pulp.LpVariable("cap_elec", lowBound=0, upBound=20.0)
    cap_h2    = pulp.LpVariable("cap_h2", lowBound=0, upBound=50.0)
    h2_prod      = [pulp.LpVariable(f"h2_prod_{t}", lowBound=0) for t in range(T)]
    h2_charge    = [pulp.LpVariable(f"h2_ch_{t}", lowBound=0, upBound=h2_storage_pmax) for t in range(T)]
    h2_discharge = [pulp.LpVariable(f"h2_dis_{t}", lowBound=0, upBound=h2_storage_pmax) for t in range(T)]
    h2_soc       = [pulp.LpVariable(f"h2_soc_{t}", lowBound=0) for t in range(T)]

    prob += (pulp.lpSum(thermal_cost * p_thermal[t] for t in range(T)) +
             pulp.lpSum(curtail_penalty * curtail[t] for t in range(T)) +
             cap_elec * elec_invest_per_mw * elec_annual +
             cap_h2 * h2_invest_per_kg * h2_annual)

    for t in range(T):
        prob += p_thermal[t] + (wind[t] + pv[t] - curtail[t]) == load[t] + p_elec[t]
        prob += curtail[t] <= wind[t] + pv[t]
        prob += p_elec[t] <= cap_elec
        prob += h2_prod[t] == p_elec[t] * 1000 * elec_eff
        prob += h2_prod[t] + h2_discharge[t] == h2_load[t] + h2_charge[t]
        prob += h2_soc[t] <= cap_h2

    prob += h2_soc[0] == h2_charge[0] - h2_discharge[0]
    for t in range(1, T):
        prob += h2_soc[t] == h2_soc[t-1] + h2_charge[t-1] - h2_discharge[t-1]
    prob += h2_soc[T-1] + h2_charge[T-1] - h2_discharge[T-1] == 0

    solver = pulp.HiGHS(msg=0)
    prob.solve(solver)
    
    res = {
        "status": pulp.LpStatus[prob.status],
        "cost": pulp.value(prob.objective),
        "cap_elec": pulp.value(cap_elec),
        "cap_h2": pulp.value(cap_h2),
        "wind": wind, "pv": pv, "load": load,
        "p_thermal": [p_thermal[t].varValue for t in range(T)],
        "p_elec": [p_elec[t].varValue for t in range(T)],
        "h2_prod": [h2_prod[t].varValue for t in range(T)],
        "h2_load": h2_load
    }
    return res

# ==================== 运行模型并显示结果 ====================
result = run_model(curtail_penalty, elec_invest_per_mw, h2_load_flat,elec_eff_pct /1000.0)

if result["status"] == "Optimal":
    # 顶部指标卡
    col1, col2, col3 = st.columns(3)
    col1.metric("最优总成本", f"{result['cost']:,.2f} 元")
    col2.metric("建议电解槽容量", f"{result['cap_elec']:.3f} MW")
    col3.metric("建议储氢容量", f"{result['cap_h2']:.3f} kg")
    # 自动下载并加载中文字体
font_url = "https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf"
font_path = "NotoSansCJKsc-Regular.otf"
try:
    import urllib.request  # 🌟 补上这一行
    import matplotlib.font_manager as fm  # 🌟 补上这一行
    urllib.request.urlretrieve(font_url, font_path)
    fm.fontManager.addfont(font_path)
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']
except Exception:
    pass # 下载失败则回退到系统默认

    # 画图区：先清理旧画布，防止滑动条刷新时卡顿重叠
    plt.clf()
    plt.rcParams['axes.unicode_minus'] = False
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    hours = list(range(24))
    
    # 图1：电力平衡
    ax1.bar(hours, result["wind"], label='风电出力', color='#2ca02c', alpha=0.8)
    ax1.bar(hours, result["pv"], bottom=result["wind"], label='光伏出力', color='#ff7f0e', alpha=0.8)
    bottom_thermal = [result["wind"][t] + result["pv"][t] for t in range(24)]
    ax1.bar(hours, result["p_thermal"], bottom=bottom_thermal, label='火电出力', color='#7f7f7f', alpha=0.8)
    ax1.plot(hours, result["load"], 'k--o', label='电负荷需求', linewidth=2)
    ax1.plot(hours, result["p_elec"], 'r-s', label='电解槽耗电', linewidth=2)
    ax1.set_ylabel('功率 (MW)')
    ax1.set_title('一天 24 小时电力供需平衡图', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # 图2：氢气平衡
    ax2.bar(hours, result["h2_prod"], label='电解水制氢量', color='#1f77b4', alpha=0.8, width=0.6)
    ax2.plot(hours, result["h2_load"], 'k--', label='氢气需求', linewidth=2)
    ax2.set_xlabel('时间 (小时)')
    ax2.set_ylabel('氢气流量 (kg)')
    ax2.set_title('一天 24 小时氢气生产与消耗', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    
    # 在网页中显示图表
    st.pyplot(fig,clear_figure=True)
else:
    st.error("模型未能求解出最优解，请检查参数设置。")
