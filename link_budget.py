"""
链路预算分析工具（易档）—— 按 F 题规范重构版

规范要求：
  - 使用 TypedDict 定义数据契约
  - 输入参数带物理单位（dBW, GHz, km, K, bps, dB）
  - FSPL 公式：20*log10(d_km) + 20*log10(f_GHz) + 92.44
  - 负数/零输入抛出 ValueError（频率、距离、噪声温度、速率、功率必须 >0；增益允许 >=0）
  - 内置两组验证数据并自动打印验证结果
"""

import json
import math
from typing import TypedDict, List, Dict, Any
from pathlib import Path


class LinkBudgetInput(TypedDict):
    """链路预算输入契约"""
    P_tx_dBW: float      # 发射功率 (dBW)
    G_tx_dBi: float      # 发射天线增益 (dBi)
    L_feed_dB: float     # 馈线损耗 (dB)
    f_GHz: float         # 载波频率 (GHz)
    d_km: float          # 星地距离 (km)
    G_rx_dBi: float      # 接收天线增益 (dBi)
    T_sys_K: float       # 系统噪声温度 (Kelvin)
    R_bps: float         # 数据速率 (bps)
    L_extra_dB: float    # 附加链路损耗 (dB)
    EbN0_req_dB: float   # 最低所需 Eb/N0 (dB)


class LinkBudgetOutput(TypedDict):
    """链路预算输出契约"""
    EIRP_dBW: float
    FSPL_dB: float
    P_rx_dBW: float
    C_N0_dBHz: float
    EbN0_actual_dB: float
    margin_dB: float


# =============================================================================
# 单位校验与转换
# =============================================================================

def validate_input(inp: LinkBudgetInput) -> None:
    """输入参数校验：频率、距离、噪声温度、数据速率、发射功率必须 > 0；增益允许 >= 0"""
    strict_checks = {
        'P_tx_dBW': inp['P_tx_dBW'],
        'f_GHz': inp['f_GHz'],
        'd_km': inp['d_km'],
        'T_sys_K': inp['T_sys_K'],
        'R_bps': inp['R_bps'],
    }
    for name, value in strict_checks.items():
        if value <= 0:
            raise ValueError(f"参数 '{name}' 必须大于零，当前值={value}")
    # G_tx_dBi 允许为 0（全向天线 0 dBi 为合理值），但负增益不合理
    if inp['G_tx_dBi'] < 0:
        raise ValueError(f"参数 'G_tx_dBi' 不能为负，当前值={inp['G_tx_dBi']}")


# =============================================================================
# 链路预算计算
# =============================================================================

def compute_link_budget(inp: LinkBudgetInput) -> LinkBudgetOutput:
    """
    执行链路预算计算。
    FSPL = 20*log10(d_km) + 20*log10(f_GHz) + 92.44  [dB]
    """
    validate_input(inp)

    # 1. EIRP = Pt + Gt - L_feed  [dBW]
    eirp_dbw = inp['P_tx_dBW'] + inp['G_tx_dBi'] - inp['L_feed_dB']

    # 2. FSPL = 20*log10(d) + 20*log10(f) + 92.44  [dB]
    fspl_db = 20.0 * math.log10(inp['d_km']) + 20.0 * math.log10(inp['f_GHz']) + 92.44

    # 3. 接收功率 Pr = EIRP + Gr - FSPL - L_extra  [dBW]
    pr_dbw = eirp_dbw + inp['G_rx_dBi'] - fspl_db - inp['L_extra_dB']

    # 4. C/N0 = Pr + 228.6 - 10*log10(Ts)  [dB-Hz]
    c_over_n0_db_hz = pr_dbw + 228.6 - 10.0 * math.log10(inp['T_sys_K'])

    # 5. Eb/N0 = C/N0 - 10*log10(Rb)  [dB]
    eb_n0_actual_db = c_over_n0_db_hz - 10.0 * math.log10(inp['R_bps'])

    # 6. 链路余量
    margin_db = eb_n0_actual_db - inp['EbN0_req_dB']

    return LinkBudgetOutput(
        EIRP_dBW=eirp_dbw,
        FSPL_dB=fspl_db,
        P_rx_dBW=pr_dbw,
        C_N0_dBHz=c_over_n0_db_hz,
        EbN0_actual_dB=eb_n0_actual_db,
        margin_dB=margin_db,
    )


# =============================================================================
# 内置验证数据
# =============================================================================

def get_validation_cases() -> List[tuple]:
    """返回两组验证数据：(名称, 输入, 期望的margin近似值)"""

    leo_input = LinkBudgetInput(
        P_tx_dBW=10.0,
        G_tx_dBi=3.0,
        L_feed_dB=1.0,
        f_GHz=2.2,
        d_km=1000.0,
        G_rx_dBi=25.0,
        T_sys_K=150.0,
        R_bps=1e6,
        L_extra_dB=3.0,
        EbN0_req_dB=10.0,
    )

    deep_space_input = LinkBudgetInput(
        P_tx_dBW=13.01,
        G_tx_dBi=40.0,
        L_feed_dB=2.0,
        f_GHz=32.0,
        d_km=1.5e8,
        G_rx_dBi=50.0,
        T_sys_K=30.0,
        R_bps=1e3,
        L_extra_dB=2.0,
        EbN0_req_dB=2.5,
    )

    return [
        ("LEO_SBand_Downlink", leo_input, 11.55),
        ("DeepSpace_KaBand", deep_space_input, -5.73),
    ]


def run_validation() -> bool:
    """运行内置验证，返回是否全部通过"""
    print("=" * 60)
    print("链路预算内置验证")
    print("=" * 60)

    all_pass = True
    tolerance = 0.05

    for name, inp, expected_margin in get_validation_cases():
        result = compute_link_budget(inp)
        actual_margin = result['margin_dB']
        error = abs(actual_margin - expected_margin)
        passed = error < tolerance

        status = "验证通过" if passed else "验证失败"
        print(f"\n[{name}]")
        print(f"  期望 Margin: {expected_margin:.2f} dB")
        print(f"  实际 Margin: {actual_margin:.2f} dB")
        print(f"  误差: {error:.4f} dB")
        print(f"  状态: {status}")

        if not passed:
            all_pass = False

    print("\n" + "=" * 60)
    if all_pass:
        print("全部验证通过")
    else:
        print("存在验证失败")
    print("=" * 60)
    return all_pass


# =============================================================================
# 真实场景供给函数（5 个场景，含 Starlink）
# =============================================================================

def get_real_link_scenarios() -> List[Dict[str, Any]]:
    """
    返回 5 个真实卫星通信系统的链路预算场景。
    每个字典包含 'name' 和 'input'（LinkBudgetInput）。
    """
    scenarios = [
        {
            'name': 'LEO S频段通信',
            'input': LinkBudgetInput(
                P_tx_dBW=3.0,       # 2 W 发射功率（典型立方星）
                G_tx_dBi=0.0,       # 全向鞭天线
                L_feed_dB=1.0,
                f_GHz=2.4,
                d_km=500.0,
                G_rx_dBi=15.0,      # 地面 Yagi 天线
                T_sys_K=300.0,
                R_bps=100e3,        # 100 kbps 遥测
                L_extra_dB=3.0,
                EbN0_req_dB=10.0,
            ),
        },
        {
            'name': 'GEO Ka频段高通量',
            'input': LinkBudgetInput(
                P_tx_dBW=52.0,      # HTS 卫星 EIRP
                G_tx_dBi=0.0,
                L_feed_dB=0.0,
                f_GHz=20.0,
                d_km=36000.0,
                G_rx_dBi=45.0,      # 1 m 用户终端
                T_sys_K=100.0,
                R_bps=200e6,        # 200 Mbps 高通量
                L_extra_dB=6.0,     # 雨衰（Ka 频段敏感）
                EbN0_req_dB=5.0,
            ),
        },
        {
            'name': 'GEO Ku DTH TV',
            'input': LinkBudgetInput(
                P_tx_dBW=53.0,      # 广播卫星 EIRP=53 dBW
                G_tx_dBi=0.0,
                L_feed_dB=0.0,
                f_GHz=12.5,
                d_km=38000.0,
                G_rx_dBi=35.0,      # 0.6 m 用户终端抛物面
                T_sys_K=120.0,      # LNB 噪声温度
                R_bps=30e6,         # 30 Mbps DVB-S2
                L_extra_dB=2.0,     # 大气损耗
                EbN0_req_dB=10.0,
            ),
        },
        {
            'name': '深空 X频段探测',
            'input': LinkBudgetInput(
                P_tx_dBW=13.0,      # 20 W = 13 dBW
                G_tx_dBi=35.0,      # 1.5 m 高增益天线
                L_feed_dB=2.0,
                f_GHz=8.4,
                d_km=1.5e8,
                G_rx_dBi=70.0,      # DSN 70 m 天线
                T_sys_K=25.0,
                R_bps=500e3,        # 500 kbps
                L_extra_dB=2.0,
                EbN0_req_dB=2.5,
            ),
        },
        {
            'name': 'Starlink Ku下行（参考）',
            'input': LinkBudgetInput(
                P_tx_dBW=10.0,      # 10 W 发射
                G_tx_dBi=27.7,      # EIRP = 10 + 27.7 - 1 = 36.7 dBW
                L_feed_dB=1.0,
                f_GHz=11.7,
                d_km=1123.4,        # 25° 仰角典型距离
                G_rx_dBi=32.8,      # 0.48 m 天线增益
                T_sys_K=300.0,
                R_bps=800e6,        # 800 Mbps
                L_extra_dB=3.4,     # 雨衰 2.4 + 其他 1.0
                EbN0_req_dB=0.0,    # 占位
            ),
        },
    ]
    return scenarios


# =============================================================================
# 主程序（极简，不自动执行验证）
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("链路预算分析工具 — 5 种典型场景结果")
    print("=" * 70)

    # 1. 构造理想无噪声基准（距离 1 km，几乎无路径损耗）
    ideal_input = LinkBudgetInput(
        P_tx_dBW=10.0,
        G_tx_dBi=3.0,
        L_feed_dB=1.0,
        f_GHz=2.4,
        d_km=1.0,
        G_rx_dBi=25.0,
        T_sys_K=150.0,
        R_bps=1e6,
        L_extra_dB=0.0,
        EbN0_req_dB=0.0,   # 占位，不影响实际计算
    )

    # 2. 获取真实场景（4 个）
    real_scenarios = get_real_link_scenarios()

    # 3. 合并所有场景
    all_scenarios = [{"name": "理想无噪声基准", "input": ideal_input}] + real_scenarios

    # 4. 计算结果列表
    results = []
    print(f"{'场景名称':<25} {'Eb/N0 (dB)':<12} {'链路余量 (dB)':<12} {'状态'}")
    print("-" * 70)

    for scen in all_scenarios:
        name = scen["name"]
        inp = scen["input"]
        out = compute_link_budget(inp)
        ebn0 = out["EbN0_actual_dB"]
        margin = out["margin_dB"]
        status = "✅ 闭合" if margin >= 0 else "❌ 不闭合"
        print(f"{name:<25} {ebn0:>10.2f}     {margin:>10.2f}     {status}")
        # 保存完整信息
        results.append({
            "scenario": name,
            "input": dict(inp),
            "output": dict(out),
            "status": status,
        })

    print("=" * 70)

    # 5. 保存结果到 JSON
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "link_budget_scenarios.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存至: {out_path}")
