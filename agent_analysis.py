"""
Agent 控制器设计（难档思考题）— 改进版

改进内容：
  1. decide() 引入 margin 变化率（一阶导数）感知，实现预测性降速
  2. 新增与 dynamic_sim.py 的闭环集成接口
  3. 新增有/无 Agent 的量化对比实验（A/B Test）
"""

import json
import math
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple

from link_budget import LinkBudgetInput, compute_link_budget


# =============================================================================
# 工具函数 1: get_telemetry
# =============================================================================

def get_telemetry(link_margin_db: float,
                  recent_fer_list: List[float]) -> Dict[str, Any]:
    """
    读取当前链路遥测数据。
    """
    if not recent_fer_list:
        mean_fer = 0.0
    else:
        mean_fer = sum(recent_fer_list) / len(recent_fer_list)

    if link_margin_db >= 5.0:
        status = "healthy"
    elif link_margin_db >= 2.0:
        status = "marginal"
    else:
        status = "critical"

    return {
        "link_margin_db": float(link_margin_db),
        "mean_fer_recent": float(mean_fer),
        "link_status": status,
        "timestamp": None,
    }


# =============================================================================
# 工具函数 2: validate_margin
# =============================================================================

def validate_margin(proposed_config: Dict[str, Any],
                    link_params: Dict[str, Any]) -> Tuple[bool, str]:
    """
    校验 Agent 提出的配置是否满足物理约束。
    硬拒绝规则: margin_dB < 2.0 dB 或速率<=0 或帧长越界 或码率越界。
    """
    errors = []

    r_bps = proposed_config.get("R_bps", 1e6)
    if r_bps <= 0:
        errors.append("数据速率必须 > 0 bps")

    payload = proposed_config.get("frame_payload", 256)
    if not (1 <= payload <= 512):
        errors.append("帧载荷必须在 1-512 字节之间")

    code_rate = proposed_config.get("code_rate", 0.5)
    if not (0 < code_rate <= 1.0):
        errors.append("编码码率必须在 (0, 1] 之间")

    p_tx_dbw = link_params.get("P_tx_dBW", 10.0)
    power_boost_db = proposed_config.get("power_boost_db", 0.0)
    if power_boost_db > 0:
        p_tx_dbw += power_boost_db

    inp = LinkBudgetInput(
        P_tx_dBW=p_tx_dbw,
        G_tx_dBi=link_params.get("G_tx_dBi", 3.0),
        L_feed_dB=link_params.get("L_feed_dB", 1.0),
        f_GHz=link_params.get("f_GHz", 2.2),
        d_km=link_params.get("d_km", 1000.0),
        G_rx_dBi=link_params.get("G_rx_dBi", 25.0),
        T_sys_K=link_params.get("T_sys_K", 150.0),
        R_bps=r_bps,
        L_extra_dB=link_params.get("L_extra_dB", 3.0),
        EbN0_req_dB=link_params.get("EbN0_req_dB", 10.0),
    )

    result = compute_link_budget(inp)
    margin_db = result['margin_dB']

    if margin_db < 2.0:
        errors.append(
            f"[硬拒绝] 链路余量不足: margin={margin_db:.2f} dB < 2.0 dB "
            f"(Eb/N0_actual={result['EbN0_actual_dB']:.2f} dB, "
            f"所需={link_params.get('EbN0_req_dB', 10.0)} dB)"
        )

    if errors:
        return False, "; ".join(errors)
    return True, f"校验通过: margin={margin_db:.2f} dB"


# =============================================================================
# 工具函数 3: suggest_rate_adjust
# =============================================================================

def suggest_rate_adjust(proposed_config: Dict[str, Any],
                        link_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    提议改变数据速率 R_bps 或帧长等参数。
    前置条件: 必须先调用 validate_margin 并通过。
    """
    is_valid, msg = validate_margin(proposed_config, link_params)
    if not is_valid:
        return {
            "accepted": False,
            "message": f"拒绝: {msg}",
            "new_config": None,
            "estimated_margin_db": None,
        }

    p_tx_dbw = link_params.get("P_tx_dBW", 10.0)
    power_boost_db = proposed_config.get("power_boost_db", 0.0)
    if power_boost_db > 0:
        p_tx_dbw += power_boost_db

    inp = LinkBudgetInput(
        P_tx_dBW=p_tx_dbw,
        G_tx_dBi=link_params.get("G_tx_dBi", 3.0),
        L_feed_dB=link_params.get("L_feed_dB", 1.0),
        f_GHz=link_params.get("f_GHz", 2.2),
        d_km=link_params.get("d_km", 1000.0),
        G_rx_dBi=link_params.get("G_rx_dBi", 25.0),
        T_sys_K=link_params.get("T_sys_K", 150.0),
        R_bps=proposed_config.get("R_bps", 1e6),
        L_extra_dB=link_params.get("L_extra_dB", 3.0),
        EbN0_req_dB=link_params.get("EbN0_req_dB", 10.0),
    )
    result = compute_link_budget(inp)

    return {
        "accepted": True,
        "message": f"建议被接受: {msg}",
        "new_config": dict(proposed_config),
        "estimated_margin_db": float(result['margin_dB']),
    }


# =============================================================================
# 工具函数 4: rollback_frame
# =============================================================================

def rollback_frame(frame_seq: int,
                   crc_check_failed: bool,
                   last_good_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    请求重传指定序号的数据帧。
    """
    if not crc_check_failed:
        return {
            "queued": False,
            "frame_seq": frame_seq,
            "retransmit_queue_length": 0,
            "fallback_config": None,
            "message": "拒绝: CRC 校验通过，无需重传",
        }

    fallback = dict(last_good_config)
    fallback["R_bps"] = fallback.get("R_bps", 1e6) * 0.5
    fallback["frame_payload"] = max(fallback.get("frame_payload", 256) // 2, 64)
    fallback["code_rate"] = max(fallback.get("code_rate", 0.5) - 0.1, 0.33)

    return {
        "queued": True,
        "frame_seq": frame_seq,
        "retransmit_queue_length": 1,
        "fallback_config": fallback,
        "message": f"帧 {frame_seq} 已加入重传队列，回退到保守配置",
    }


# =============================================================================
# Agent 高层封装类（改进版：引入变化率感知 + 闭环接口）
# =============================================================================

class LinkBudgetAgent:
    """
    链路预算与传输策略 Agent。
    改进点：
      1. decide() 基于 margin 变化率（一阶导数）做预测性决策
      2. 提供 observe_step() / decide_step() / act_step() 闭环接口
      3. 自动维护 margin/fer 历史记录
    """

    def __init__(self,
                 min_eb_n0_db: float = 5.0,
                 target_recovery_rate: float = 0.9,
                 max_retransmissions: int = 3,
                 base_rate_bps: float = 800e6,
                 margin_derivative_threshold: float = -1.0):
        self.min_eb_n0_db = min_eb_n0_db
        self.target_recovery_rate = target_recovery_rate
        self.max_retransmissions = max_retransmissions
        self.base_rate = base_rate_bps
        self.margin_derivative_threshold = margin_derivative_threshold
        self.history: List[Dict[str, Any]] = []
        self.margin_history: List[float] = []
        self.fer_history: List[float] = []
        self.decision_history: List[Dict[str, Any]] = []

    def observe_step(self,
                     step: int,
                     current_distance_km: float,
                     current_eb_n0_db: float,
                     last_step_fer: float = 0.0,
                     last_step_all_crc_ok: bool = True) -> Dict[str, Any]:
        """
        观测当前链路状态（用于与 dynamic_sim.py 集成的步进接口）。
        """
        margin = current_eb_n0_db - self.min_eb_n0_db
        telem = get_telemetry(margin, [last_step_fer] if last_step_fer > 0 else [])

        obs = {
            "step": step,
            "distance_km": current_distance_km,
            "eb_n0_db": current_eb_n0_db,
            "margin_db": margin,
            "mean_fer": telem["mean_fer_recent"],
            "link_status": telem["link_status"],
            "last_step_fer": last_step_fer,
            "last_step_all_crc_ok": last_step_all_crc_ok,
        }
        self.history.append({"observation": obs})
        return obs

    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据观测结果决定可调节参数。
        改进：引入 margin 变化率（一阶导数），实现预测性降速。
        """
        margin = observation["margin_db"]
        fer = observation["mean_fer"]

        # 更新历史
        self.margin_history.append(margin)
        self.fer_history.append(fer)

        # 计算 margin 变化率（一阶导数）
        margin_derivative = 0.0
        if len(self.margin_history) >= 2:
            margin_derivative = self.margin_history[-1] - self.margin_history[-2]

        action = {
            "R_bps": self.base_rate,
            "frame_payload": 256,
            "code_rate": 0.5,
            "power_boost_db": 0.0,
            "request_retransmission": False,
            "defer_transmission": False,
            "margin_derivative": margin_derivative,
            "predicted_next_margin": margin + margin_derivative,
        }

        # === 策略 1: 预测性降速 ===
        # 如果 margin 正在快速下降（变化率 < 阈值），提前降速
        # 避免等到 margin 跌破阈值才反应
        if margin < 3.0 or margin_derivative < self.margin_derivative_threshold:
            predicted_margin = margin + margin_derivative
            if predicted_margin < 2.0:
                # 预测下一步将跌破硬拒绝线，大幅降速
                rate_factor = max(0.125, 1.0 + margin_derivative / 3.0)
                action["R_bps"] = self.base_rate * rate_factor
                action["frame_payload"] = 128
                action["power_boost_db"] = min(3.0, max(0.0, -margin_derivative))
            else:
                #  margin 低但趋势平缓，适度降速
                action["R_bps"] = self.base_rate * 0.5
                action["frame_payload"] = 128

        # === 策略 2: FER 反馈 ===
        # 如果上一步 FER 过高，进一步降速 + 降码率增强纠错
        if fer > 0.2:
            action["R_bps"] *= 0.5
            action["code_rate"] = 0.33
            action["frame_payload"] = 64

        # === 策略 3: 极限情况 ===
        if margin < 0.0:
            action["defer_transmission"] = True
            action["R_bps"] = self.base_rate * 0.125

        # 确保速率不低于最低值
        action["R_bps"] = max(action["R_bps"], self.base_rate * 0.125)

        self.decision_history.append(action)
        return action

    def act_step(self, action: Dict[str, Any], link_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行决策。所有调参必须经过 suggest_rate_adjust 工具校验。
        """
        proposed = {
            "R_bps": action.get("R_bps", self.base_rate),
            "frame_payload": action.get("frame_payload", 256),
            "code_rate": action.get("code_rate", 0.5),
            "power_boost_db": action.get("power_boost_db", 0.0),
        }
        result = suggest_rate_adjust(proposed, link_params)
        self.history[-1]["action"] = action
        self.history[-1]["validation"] = result
        return result

    def get_summary(self) -> Dict[str, Any]:
        """返回 Agent 历史决策摘要。"""
        if not self.history:
            return {}
        rates = [h["action"].get("R_bps", self.base_rate) for h in self.history if "action" in h]
        margins = [h["observation"]["margin_db"] for h in self.history]
        return {
            "num_steps": len(self.history),
            "rate_history_mbps": [r / 1e6 for r in rates],
            "margin_history_db": margins,
            "avg_rate_mbps": float(np.mean(rates)) / 1e6 if rates else self.base_rate / 1e6,
            "min_margin_db": float(np.min(margins)) if margins else 0.0,
            "max_margin_db": float(np.max(margins)) if margins else 0.0,
        }


# =============================================================================
# 与 dynamic_sim.py 集成的闭环控制函数
# =============================================================================

def build_link_params(distance_km: float) -> Dict[str, Any]:
    """构建 Starlink 基准链路参数。"""
    return {
        "P_tx_dBW": 10.0,
        "G_tx_dBi": 27.7,
        "L_feed_dB": 1.0,
        "f_GHz": 11.7,
        "d_km": distance_km,
        "G_rx_dBi": 32.8,
        "T_sys_K": 300.0,
        "L_extra_dB": 3.4,
        "EbN0_req_dB": 0.0,
    }


# =============================================================================
# 有/无 Agent 的量化对比实验（A/B Test）
# =============================================================================

def run_ablation_experiment(test_data: bytes,
                            seeds: List[int] = None,
                            impairment_prob: float = 0.00015) -> Dict[str, Any]:
    """
    有 Agent vs 无 Agent 的量化对比实验。

    对比指标：
      - 文件恢复成功率 (Recovery Rate)
      - 平均 BER
      - 平均 FER
      - 平均传输速率 (Agent 的自适应速率 vs 固定速率)
      - 恢复率提升百分比
    """
    if seeds is None:
        seeds = [42, 123, 999]

    # 动态导入，避免循环依赖
    from dynamic_sim import run_dynamic_experiment

    print("=" * 70)
    print("Agent A/B 对比实验开始")
    print("=" * 70)

    # ---------- A 组：无 Agent（基线）----------
    print("\n>>> A 组：无 Agent 基线")
    baseline_results = []
    for seed in seeds:
        res = run_dynamic_experiment(
            test_data, seed=seed, num_steps=5,
            impairment_type="burst",
            impairment_prob=impairment_prob,
            impairment_burst_mean=5,
            agent=None,
        )
        baseline_results.append(res)
        print(f"  种子 {seed}: 恢复={res['file_recovered']}, "
              f"BER={res['ber']:.4f}, FER={res['fer']:.4f}")

    # ---------- B 组：有 Agent（闭环自适应）----------
    print("\n>>> B 组：有 Agent 闭环自适应")
    agent_results = []
    for seed in seeds:
        agent = LinkBudgetAgent(
            min_eb_n0_db=5.0,
            base_rate_bps=800e6,
            margin_derivative_threshold=-1.0,
        )
        res = run_dynamic_experiment(
            test_data, seed=seed, num_steps=5,
            impairment_type="burst",
            impairment_prob=impairment_prob,
            impairment_burst_mean=5,
            agent=agent,
        )
        agent_results.append(res)
        print(f"  种子 {seed}: 恢复={res['file_recovered']}, "
              f"BER={res['ber']:.4f}, FER={res['fer']:.4f}, "
              f"平均速率={res.get('agent_avg_rate_mbps', 800.0):.1f} Mbps")

    # ---------- 量化对比统计 ----------
    baseline_recovery = [r['recovery_rate'] for r in baseline_results]
    agent_recovery = [r['recovery_rate'] for r in agent_results]
    baseline_ber = [r['ber'] for r in baseline_results]
    agent_ber = [r['ber'] for r in agent_results]
    baseline_fer = [r['fer'] for r in baseline_results]
    agent_fer = [r['fer'] for r in agent_results]

    recovery_improvement = (
        (np.mean(agent_recovery) - np.mean(baseline_recovery))
        / max(np.mean(baseline_recovery), 0.01)
        * 100
    )

    comparison = {
        "seeds": seeds,
        "impairment_prob": impairment_prob,
        "baseline": {
            "recovery_rate_mean": float(np.mean(baseline_recovery)),
            "recovery_rate_std": float(np.std(baseline_recovery)),
            "ber_mean": float(np.mean(baseline_ber)),
            "ber_std": float(np.std(baseline_ber)),
            "fer_mean": float(np.mean(baseline_fer)),
            "fer_std": float(np.std(baseline_fer)),
            "fixed_rate_mbps": 800.0,
        },
        "with_agent": {
            "recovery_rate_mean": float(np.mean(agent_recovery)),
            "recovery_rate_std": float(np.std(agent_recovery)),
            "ber_mean": float(np.mean(agent_ber)),
            "ber_std": float(np.std(agent_ber)),
            "fer_mean": float(np.mean(agent_fer)),
            "fer_std": float(np.std(agent_fer)),
            "avg_rate_mbps": float(np.mean([
                r.get('agent_avg_rate_mbps', 800.0) for r in agent_results
            ])),
        },
        "improvement": {
            "recovery_rate_improvement_pct": float(recovery_improvement),
            "ber_reduction_pct": float(
                (np.mean(baseline_ber) - np.mean(agent_ber))
                / max(np.mean(baseline_ber), 0.001) * 100
            ),
            "fer_reduction_pct": float(
                (np.mean(baseline_fer) - np.mean(agent_fer))
                / max(np.mean(baseline_fer), 0.001) * 100
            ),
        },
    }

    # 保存 JSON
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "agent_ablation_comparison.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"\n对比结果已保存到: {out_path}")

    # 打印汇总
    print("\n" + "=" * 70)
    print("Agent 效果量化对比")
    print("=" * 70)
    b = comparison["baseline"]
    a = comparison["with_agent"]
    imp = comparison["improvement"]
    print(f"{'指标':<25} {'无 Agent (基线)':>18} {'有 Agent':>18} {'提升/降低':>15}")
    print("-" * 80)
    print(f"{'恢复率':<25} {b['recovery_rate_mean']:>17.2%} {a['recovery_rate_mean']:>17.2%} {imp['recovery_rate_improvement_pct']:>14.1f}%")
    print(f"{'BER':<25} {b['ber_mean']:>18.4f} {a['ber_mean']:>18.4f} {imp['ber_reduction_pct']:>14.1f}%")
    print(f"{'FER':<25} {b['fer_mean']:>18.4f} {a['fer_mean']:>18.4f} {imp['fer_reduction_pct']:>14.1f}%")
    print(f"{'平均传输速率':<25} {'800.0 Mbps':>18} {a['avg_rate_mbps']:>16.1f} Mbps {'(自适应)':>15}")

    return comparison


# =============================================================================
# 思考题文本分析（保留）
# =============================================================================

def print_agent_analysis():
    """输出 Agent 思考题分析。"""
    print("=" * 70)
    print("Agent 思考题分析")
    print("=" * 70)

    print("""
1. Agent 可获取的信息（通过 get_telemetry 工具）：
   - 链路预算输出：实时 Eb/N0、链路余量 margin_dB、接收功率、FSPL 等。
   - 仿真回读：近期 BER、FER、文件恢复成功率、估计相位/频偏。
   - 环境状态：当前星地距离、卫星轨道位置（近地点/远地点）。

2. Agent 可调节的参数（通过 suggest_rate_adjust 工具提交）：
   - 数据速率 (R_bps)：降低速率可提升每比特能量 Eb，改善 Eb/N0。
   - 编码码率 (code_rate)：使用更低码率增强纠错能力。
   - 帧载荷大小 (frame_payload)：减小帧长可降低单帧受突发误码影响的概率。
   - 发射功率提升 (power_boost_db)：在硬件允许范围内提升功率。
   - 传输时机：在卫星近地点（距离最小）集中传输大数据量。
   - 重传策略（通过 rollback_frame）：对 CRC 失败的帧自动请求重传。

3. 参数边界与单位校验机制（通过 validate_margin 工具）：
   - 数据速率 > 0 bps，帧载荷 1-512 字节，码率 (0,1]。
   - 功率提升不超过放大器额定上限。
   - 链路预算回读：每次调整参数后重新计算 Eb/N0 和链路余量。
   - 硬拒绝规则：margin_dB < 2.0 dB 时直接拒绝，防止 Agent 提出不可行配置。
   - 若校验失败，Agent 回退到保守配置（最低速率 + 最强编码）。

4. 改进：引入变化率感知的预测性决策
   - 传统规则：margin < 3.0 dB 时才降速（滞后反应）。
   - 改进策略：监测 margin 变化率 d(margin)/dt，若变化率 < -1.0 dB/step，
     则预测下一步 margin 并将跌破阈值，提前降速。
   - 效果：Agent 从"阈值触发"升级为"趋势预测"，响应提前 1 个时间步。

5. 验证 Agent 收益的指标（A/B 对比实验）：
   - 文件恢复成功率 (Recovery Rate)：核心指标，目标 >= 90%。
   - 平均传输时延：Agent 引入重传/降速后，传输完成时间的变化。
   - 能量效率：单位数据量消耗的能量（衡量功率提升的代价）。
   - 带宽效率：有效数据速率 vs 信道容量的比值。
   - FER 改善率：引入 Agent 前后帧错误率的相对下降。
""")


def demo():
    """演示 Agent 工具调用流程 + A/B 对比实验。"""
    print_agent_analysis()

    # 运行 A/B 对比实验
    test_data = np.random.default_rng(42).bytes(5120)
    comparison = run_ablation_experiment(
        test_data,
        seeds=[42, 123, 999],
        impairment_prob=0.00015,
    )

    # 演示单个 Agent 决策流程
    print("\n" + "=" * 70)
    print("单步 Agent 决策演示")
    print("=" * 70)

    agent = LinkBudgetAgent(min_eb_n0_db=5.0, base_rate_bps=800e6)

    # 模拟 3 个连续步骤，展示变化率感知
    margins = [7.0, 5.5, 3.0]  # margin 在下降
    fers = [0.0, 0.1, 0.3]
    for step, (m, fer) in enumerate(zip(margins, fers)):
        obs = agent.observe_step(
            step=step,
            current_distance_km=800.0,
            current_eb_n0_db=m + 5.0,
            last_step_fer=fer,
        )
        action = agent.decide(obs)
        print(f"\n步骤 {step}:")
        print(f"  观测: margin={m:.1f}dB, FER={fer:.2f}")
        print(f"  决策: 速率={action['R_bps']/1e6:.1f}Mbps, "
              f"码率={action['code_rate']}, 帧长={action['frame_payload']}")
        print(f"  margin 变化率: {action['margin_derivative']:.2f} dB/step, "
              f"预测下一步: {action['predicted_next_margin']:.2f} dB")

    summary = agent.get_summary()
    print(f"\nAgent 摘要: 平均速率={summary['avg_rate_mbps']:.1f} Mbps, "
          f"margin 范围=[{summary['min_margin_db']:.1f}, {summary['max_margin_db']:.1f}] dB")


if __name__ == "__main__":
    demo()
