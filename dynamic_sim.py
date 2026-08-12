"""
动态星地链路端到端仿真主程序（难档）— 修正版

物理假设：
  - 550 km LEO 完整可视弧段 ~600 s，但链路只在仰角≥25° 时可用
  - 可用窗口约 150 s，距离范围 550~1223 km，Eb/N0 约 5.3~12.3 dB
  - 采用 Starlink 基准参数：11.7 GHz, 800 Mbps, 32.8 dBi, 300 K

核心修正（对比用户上版）：
  1. t_span 改回 150 s（链路可用窗口，非完整可视弧段）
  2. 每段独立解调解码 + 独立帧解析，避免错误段污染正确段
  3. 收集所有 CRC 通过帧后按全局序号排序，统一解压
  4. 恢复 BER 计算
  5. 支持 Agent 闭环自适应（agent 参数）
  6. 每帧记录 CRC 结果与所属 step 映射，便于追溯失败原因
"""

import json
import math
import zlib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from comm_core import (
    ImpairmentInjector,
    ConvolutionalEncoder, ViterbiDecoder,
    build_frame, parse_frames,
    bpsk_modulate, bpsk_demodulate,
    compensate_phase_with_sync_word, generate_sync_word_symbols,
    awgn_channel, add_carrier_impairment,
)
from link_budget import LinkBudgetInput, compute_link_budget


# =============================================================================
# 轨道力学常数
# =============================================================================
R_EARTH_KM = 6371.0
H_LEO_KM = 550.0
MU_EARTH = 3.986004418e14


def orbital_period_sec(altitude_km: float) -> float:
    a_m = (R_EARTH_KM + altitude_km) * 1000.0
    return 2.0 * math.pi * math.sqrt(a_m ** 3 / MU_EARTH)


def distance_trajectory_km(num_steps: int = 5,
                           t_span_sec: float = 150.0) -> Tuple[np.ndarray, np.ndarray]:
    """生成链路可用窗口（仰角≥25°）的距离轨迹，远→近→远"""
    R = R_EARTH_KM
    h = H_LEO_KM
    T = orbital_period_sec(h)
    omega = 2.0 * math.pi / T
    t = np.linspace(0, t_span_sec, num_steps)
    d = np.sqrt((R + h) ** 2 + R ** 2 - 2.0 * R * (R + h) * np.cos(omega * t))
    return t, d


# =============================================================================
# 动态链路预算（Starlink 基准，800 Mbps）
# =============================================================================

def compute_dynamic_eb_n0(distance_km: float,
                          data_rate_bps: float = 800e6,
                          transmit_power_w: float = 10.0,
                          antenna_gain_tx_dbi: float = 27.7,
                          antenna_gain_rx_dbi: float = 32.8,
                          system_noise_temp_k: float = 300.0,
                          carrier_freq_ghz: float = 11.7,
                          additional_loss_db: float = 3.4,
                          required_eb_n0_db: float = 0.0) -> float:
    p_tx_dbw = 10.0 * math.log10(transmit_power_w)
    feeder_loss_db = 1.0
    inp = LinkBudgetInput(
        P_tx_dBW=p_tx_dbw,
        G_tx_dBi=antenna_gain_tx_dbi,
        L_feed_dB=feeder_loss_db,
        f_GHz=carrier_freq_ghz,
        d_km=distance_km,
        G_rx_dBi=antenna_gain_rx_dbi,
        T_sys_K=system_noise_temp_k,
        R_bps=data_rate_bps,
        L_extra_dB=additional_loss_db,
        EbN0_req_dB=required_eb_n0_db,
    )
    result = compute_link_budget(inp)
    return result['EbN0_actual_dB']


# =============================================================================
# 单次动态实验（统一压缩 + 分段传输 + 每段独立接收 + 统一解压）
# =============================================================================

def run_dynamic_experiment(test_data: bytes,
                           seed: int,
                           num_steps: int = 5,
                           impairment_type: str = "burst",
                           impairment_prob: float = 0.00015,
                           impairment_burst_mean: int = 5,
                           impairment_attenuation_db: float = 3.0,
                           frame_payload: int = 256,
                           agent=None) -> Dict[str, Any]:
    """
    单次动态实验：链路可用窗口内传输一个完整文件。
    每段独立接收解析，避免错误段污染正确段。
    支持 Agent 闭环自适应（agent 不为 None 时启用）。
    """
    rng = np.random.default_rng(seed)
    injector = ImpairmentInjector(seed=seed + 111)

    # 1. 距离轨迹与 Eb/N0 轨迹（链路可用窗口）
    t_sec, dist_km_traj = distance_trajectory_km(num_steps, t_span_sec=150.0)
    eb_n0_traj = [compute_dynamic_eb_n0(d) for d in dist_km_traj]

    # 2. 统一压缩整个文件
    compressed = zlib.compress(test_data)
    comp_len = len(compressed)

    # 3. 全局生成所有帧（序号从 0 开始连续递增）
    all_frames = []  # (seq, frame_bytes)
    seq = 0
    for i in range(0, comp_len, frame_payload):
        chunk = compressed[i:i + frame_payload]
        all_frames.append((seq, build_frame(seq, chunk)))
        seq += 1
    total_tx_frames = len(all_frames)

    # 4. 按时间步均匀分组，并建立 seq -> step 映射
    frames_per_step = []
    base = total_tx_frames // num_steps
    rem = total_tx_frames % num_steps
    for step in range(num_steps):
        n = base + (1 if step < rem else 0)
        frames_per_step.append(n)

    step_frames_list = []  # 每段包含的帧列表
    seq_to_step = {}       # 帧序号 -> 时间步映射
    idx = 0
    for step in range(num_steps):
        n = frames_per_step[step]
        seg_frames = all_frames[idx:idx + n]
        step_frames_list.append(seg_frames)
        for s, _ in seg_frames:
            seq_to_step[s] = step
        idx += n

    # 5. 每段编码、调制、加同步字前导
    encoder = ConvolutionalEncoder()
    decoder = ViterbiDecoder()
    sync_symbols = generate_sync_word_symbols()

    transmitted_segments = []
    segment_encoded_refs = []

    for seg_frames in step_frames_list:
        if not seg_frames:
            transmitted_segments.append(sync_symbols.copy())
            segment_encoded_refs.append(np.array([], dtype=np.int8))
            continue
        raw = b''.join(f[1] for f in seg_frames)
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.int8)
        enc = encoder.encode_with_tail(bits)
        segment_encoded_refs.append(enc)
        sym = bpsk_modulate(enc)
        seg_tx = np.concatenate([sync_symbols, sym])
        transmitted_segments.append(seg_tx)

    # 6. 每段独立过信道（支持 Agent 闭环自适应速率）
    received_segments = []
    step_rates = []        # 记录每步实际使用的速率
    step_eb_n0 = []        # 记录每步实际的 Eb/N0
    step_decisions = []    # 记录 Agent 决策
    step_results = []      # 记录每步接收结果（用于 Agent 下一步反馈）

    for step, seg_tx in enumerate(transmitted_segments):
        # === Agent 闭环：观测 → 决策 → 验证 → 调整速率 ===
        data_rate_bps = 800e6
        if agent is not None:
            dist_km = dist_km_traj[step]
            base_eb_n0 = compute_dynamic_eb_n0(dist_km)  # 默认速率下的 Eb/N0

            # 上一步的 FER 反馈
            last_step_fer = 0.0
            last_step_all_crc_ok = True
            if step_results:
                last_step_fer = step_results[-1]['fer']
                last_step_all_crc_ok = step_results[-1]['all_crc_ok']

            obs = agent.observe_step(
                step=step,
                current_distance_km=dist_km,
                current_eb_n0_db=base_eb_n0,
                last_step_fer=last_step_fer,
                last_step_all_crc_ok=last_step_all_crc_ok,
            )
            action = agent.decide(obs)

            # 验证决策
            from agent_analysis import build_link_params
            link_params = build_link_params(dist_km)
            validation = agent.act_step(action, link_params)

            if validation['accepted']:
                data_rate_bps = validation['new_config']['R_bps']
            else:
                # 校验失败，使用保守配置
                data_rate_bps = 800e6 * 0.25

            step_decisions.append({
                'step': step,
                'action': action,
                'validation': validation,
                'rate_mbps': data_rate_bps / 1e6,
            })

            # 用 Agent 决定的速率重新计算 Eb/N0
            eb_n0 = compute_dynamic_eb_n0(dist_km, data_rate_bps=data_rate_bps)
        else:
            eb_n0 = eb_n0_traj[step]
            step_decisions.append(None)

        step_rates.append(data_rate_bps)
        step_eb_n0.append(eb_n0)

        phase_deg = float(rng.uniform(0, 30))
        impaired = add_carrier_impairment(
            seg_tx,
            phase_offset_rad=math.radians(phase_deg),
            freq_offset_hz=0.0,
            sample_rate=1.0
        )
        rx = awgn_channel(impaired, eb_n0, code_rate=0.5, seed=seed + step)

        if impairment_type == "burst":
            rx = injector.burst_error(rx, prob=impairment_prob, burst_len_mean=impairment_burst_mean)
        elif impairment_type == "fading":
            rx = injector.fading_db(rx, attenuation_db=impairment_attenuation_db)

        received_segments.append(rx)

    # 7. 每段独立接收：载波同步 → 解调 → 译码 → 帧解析
    all_valid_frames = []
    frame_results = []     # 每帧的 CRC 结果与 step 映射
    total_frames_recv = 0
    crc_ok = 0
    crc_fail = 0
    all_demod_bits = []
    all_encoded_refs_used = []

    for step, rx_seg in enumerate(received_segments):
        enc_ref = segment_encoded_refs[step]
        if len(enc_ref) == 0:
            step_results.append({'fer': 0.0, 'crc_ok': 0, 'total': 0, 'all_crc_ok': True})
            continue

        # 载波同步
        try:
            compensated, _ = compensate_phase_with_sync_word(rx_seg, sync_symbols)
        except Exception:
            all_encoded_refs_used.append(enc_ref)
            step_results.append({'fer': 1.0, 'crc_ok': 0, 'total': 0, 'all_crc_ok': False})
            continue

        data_signal = compensated[len(sync_symbols):]
        demod_bits = bpsk_demodulate(data_signal)
        all_demod_bits.append(demod_bits)
        all_encoded_refs_used.append(enc_ref)

        # Viterbi 译码
        try:
            decoded_bits = decoder.decode(demod_bits)
        except Exception:
            step_results.append({'fer': 1.0, 'crc_ok': 0, 'total': 0, 'all_crc_ok': False})
            continue

        pad_len = (8 - (len(decoded_bits) % 8)) % 8
        if pad_len:
            decoded_bits = np.concatenate([decoded_bits, np.zeros(pad_len, dtype=np.int8)])

        # 帧解析（每段独立）
        frames_info = parse_frames(decoded_bits)
        step_total = len(frames_info)
        step_crc_ok = sum(1 for _, _, ok in frames_info if ok)
        step_fer = (step_total - step_crc_ok) / max(step_total, 1)

        step_results.append({
            'fer': step_fer,
            'crc_ok': step_crc_ok,
            'total': step_total,
            'all_crc_ok': step_crc_ok == step_total and step_total > 0,
        })

        total_frames_recv += step_total
        crc_ok += step_crc_ok
        crc_fail += (step_total - step_crc_ok)

        # 记录每帧的 CRC 结果与所属 step 映射
        for s, p, ok in frames_info:
            frame_step = seq_to_step.get(int(s), -1)
            frame_results.append({
                'seq': int(s),
                'crc_ok': bool(ok),
                'step': frame_step,
                'dist_km': float(dist_km_traj[frame_step]) if 0 <= frame_step < num_steps else 0.0,
                'eb_n0_db': float(step_eb_n0[frame_step]) if 0 <= frame_step < num_steps else 0.0,
            })
            if ok:
                all_valid_frames.append((s, p))

    # 8. 按全局序号排序，去重，拼接压缩流
    all_valid_frames.sort(key=lambda x: x[0])
    seen = set()
    deduped = []
    for s, p in all_valid_frames:
        if s not in seen:
            seen.add(s)
            deduped.append((s, p))
    compressed_recovered = b''.join(p for _, p in deduped)

    # 9. 统一解压
    try:
        recovered = zlib.decompress(compressed_recovered)
        exact_match = (recovered == test_data)
        file_recovered = True
    except Exception:
        recovered = None
        exact_match = False
        file_recovered = False

    # 10. BER 计算（跨所有段）
    if all_demod_bits and all_encoded_refs_used:
        ber_vals = []
        for db, er in zip(all_demod_bits, all_encoded_refs_used):
            ml = min(len(db), len(er))
            if ml > 0:
                ber_vals.append(int(np.sum(db[:ml] != er[:ml])) / ml)
        ber = float(np.mean(ber_vals)) if ber_vals else 0.5
    else:
        ber = 0.5

    fer = crc_fail / max(total_frames_recv, 1)

    # 11. 每步统计（含 Agent 决策信息）
    per_step = []
    for step in range(num_steps):
        per_step.append({
            'step': step,
            'time_s': float(t_sec[step]),
            'dist_km': float(dist_km_traj[step]),
            'eb_n0_db': step_eb_n0[step],
            'rate_mbps': step_rates[step] / 1e6,
            'fer': step_results[step]['fer'] if step < len(step_results) else 0.0,
        })

    # Agent 平均速率
    agent_avg_rate_mbps = None
    if agent is not None:
        agent_avg_rate_mbps = float(np.mean([r / 1e6 for r in step_rates]))

    return {
        'seed': seed,
        'impairment_type': impairment_type,
        'impairment_prob': impairment_prob,
        'num_steps': num_steps,
        'total_tx_frames': total_tx_frames,
        'total_frames': total_frames_recv,
        'crc_ok_frames': crc_ok,
        'crc_fail_frames': crc_fail,
        'ber': ber,
        'fer': fer,
        'file_recovered': file_recovered,
        'exact_match': exact_match,
        'compressed_size': comp_len,
        'recovered_compressed_size': len(compressed_recovered),
        'recovery_rate': 1.0 if file_recovered else 0.0,
        'per_step': per_step,
        'frame_results': frame_results,
        'agent_decisions': step_decisions,
        'agent_avg_rate_mbps': agent_avg_rate_mbps,
    }


# =============================================================================
# 主程序
# =============================================================================

def print_table(headers: List[str], rows: List[List[str]]) -> None:
    col_widths = [max(len(str(r[i])) for r in [headers] + rows) + 2 for i in range(len(headers))]
    sep = "+" + "+".join("-" * w for w in col_widths) + "+"
    def fmt_row(row):
        return "|" + "|".join(str(v).center(col_widths[i]) for i, v in enumerate(row)) + "|"
    print(sep)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)


def main():
    print("=" * 70)
    print("动态星地链路端到端仿真（难档）— 链路可用窗口 150s, 550~1223 km")
    print("=" * 70)

    test_data = np.random.default_rng(42).bytes(5120)
    test_path = Path(__file__).parent / "test_data" / "test_file_dynamic.bin"
    test_path.parent.mkdir(exist_ok=True)
    test_path.write_bytes(test_data)
    print(f"测试文件已生成: {test_path} ({len(test_data)} bytes)")

    seeds = [42, 123, 999]
    prob_levels = [0.000, 0.00015]
    all_results = []

    for prob in prob_levels:
        print(f"\n{'='*70}")
        print(f"突发误码概率 = {prob:.5f}")
        print(f"{'='*70}")
        for seed in seeds:
            res = run_dynamic_experiment(
                test_data, seed=seed, num_steps=5,
                impairment_type="burst",
                impairment_prob=prob,
                impairment_burst_mean=5,
            )
            all_results.append(res)
            print(f"  种子 {seed}: TX帧={res['total_tx_frames']}, "
                  f"CRC正确={res['crc_ok_frames']}, CRC错误={res['crc_fail_frames']}, "
                  f"BER={res['ber']:.4f}, FER={res['fer']:.4f}, "
                  f"恢复={'成功' if res['file_recovered'] else '失败'}")

    # 按 prob 分组统计
    summary_by_prob = {}
    for prob in prob_levels:
        group = [r for r in all_results if r['impairment_prob'] == prob]
        ber_vals = [r['ber'] for r in group]
        fer_vals = [r['fer'] for r in group]
        recovery_vals = [r['recovery_rate'] for r in group]
        summary_by_prob[prob] = {
            'ber_mean': float(np.mean(ber_vals)),
            'ber_std': float(np.std(ber_vals)),
            'fer_mean': float(np.mean(fer_vals)),
            'fer_std': float(np.std(fer_vals)),
            'recovery_rate_mean': float(np.mean(recovery_vals)),
            'recovery_rate_std': float(np.std(recovery_vals)),
        }

    # 保存 JSON
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "dynamic_sim_results.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            'seeds': seeds,
            'prob_levels': prob_levels,
            'per_seed_results': all_results,
            'summary_by_prob': summary_by_prob,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n详细结果已保存到: {out_path}")

    # 汇总表格
    print("\n" + "=" * 70)
    print("跨种子汇总统计（按突发误码概率分组）")
    print("=" * 70)
    print_table(
        ["突发概率", "BER 均值", "BER 标准差", "FER 均值", "FER 标准差", "恢复率均值", "恢复率标准差"],
        [
            [f"{prob:.5f}",
             f"{s['ber_mean']:.4f}", f"{s['ber_std']:.4f}",
             f"{s['fer_mean']:.4f}", f"{s['fer_std']:.4f}",
             f"{s['recovery_rate_mean']:.2%}", f"{s['recovery_rate_std']:.2%}"]
            for prob, s in summary_by_prob.items()
        ]
    )

    # 远近地点趋势（取 prob=0.00015 展示）
    print("\n" + "=" * 70)
    print("远/近地点性能趋势（prob=0.00015）")
    print("=" * 70)
    for res in all_results:
        if res['impairment_prob'] != 0.00015:
            continue
        per = res['per_step']
        sorted_by_dist = sorted(per, key=lambda x: x['dist_km'])
        near = sorted_by_dist[0]
        far = sorted_by_dist[-1]
        print(f"  种子 {res['seed']}:")
        print(f"    近地点: 距离={near['dist_km']:.1f} km, Eb/N0={near['eb_n0_db']:.2f} dB")
        print(f"    远地点: 距离={far['dist_km']:.1f} km, Eb/N0={far['eb_n0_db']:.2f} dB")
        print(f"    文件恢复: {'成功' if res['file_recovered'] else '失败'}")


if __name__ == "__main__":
    main()
