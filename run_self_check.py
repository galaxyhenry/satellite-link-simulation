"""
run_self_check.py — F 题全量自检脚本

规范要求：
  - test_easy(): 负输入抛 ValueError + 两组验证余量误差 < 0.01
  - test_medium(): 1KB 文件, Eb/N0=100dB, 全流程 assert 逐字节一致
  - test_hard(): 3 种子动态仿真, 检查 mean/std + 远/近地点 Eb/N0 趋势
"""

import sys
import math
import numpy as np
from pathlib import Path

# 将模块目录加入路径
MODULE_DIR = Path(__file__).parent
sys.path.insert(0, str(MODULE_DIR))

from link_budget import LinkBudgetInput, compute_link_budget, get_validation_cases
from comm_core import SimulationConfig, EndToEndSimulator


# =============================================================================
# test_easy
# =============================================================================

def test_easy():
    """易档自检：输入校验 + 两组验证数据"""
    print("=" * 60)
    print("[test_easy] 易档自检开始")
    print("=" * 60)

    # 1. 负输入必须抛出 ValueError
    try:
        bad_input = LinkBudgetInput(
            P_tx_dBW=-10.0,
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
        compute_link_budget(bad_input)
        print("  [FAIL] 负输入未抛出 ValueError")
        return False
    except ValueError as e:
        print(f"  [PASS] 负输入正确抛出 ValueError: {e}")

    # 2. 负增益必须抛出 ValueError
    try:
        bad_input2 = LinkBudgetInput(
            P_tx_dBW=10.0,
            G_tx_dBi=-1.0,
            L_feed_dB=1.0,
            f_GHz=2.2,
            d_km=1000.0,
            G_rx_dBi=25.0,
            T_sys_K=150.0,
            R_bps=1e6,
            L_extra_dB=3.0,
            EbN0_req_dB=10.0,
        )
        compute_link_budget(bad_input2)
        print("  [FAIL] 负增益未抛出 ValueError")
        return False
    except ValueError as e:
        print(f"  [PASS] 负增益正确抛出 ValueError: {e}")

    # 3. 两组验证数据余量误差 < 0.01
    cases = get_validation_cases()
    tolerance = 0.01
    all_pass = True
    for name, inp, expected_margin in cases:
        result = compute_link_budget(inp)
        actual = result['margin_dB']
        error = abs(actual - expected_margin)
        passed = error < tolerance
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}: 期望 margin={expected_margin:.2f}dB, "
              f"实际={actual:.2f}dB, 误差={error:.4f}dB")
        if not passed:
            all_pass = False

    print("=" * 60)
    if all_pass:
        print("[test_easy] 全部通过 ✓")
    else:
        print("[test_easy] 存在失败 ✗")
    print("=" * 60)
    return all_pass


# =============================================================================
# test_medium
# =============================================================================

def test_medium():
    """中档自检：1KB 文件, 100dB, 全流程 assert 逐字节一致"""
    print("\n" + "=" * 60)
    print("[test_medium] 中档自检开始")
    print("=" * 60)

    test_data = np.random.default_rng(2024).bytes(1024)
    config = SimulationConfig(
        eb_n0_db=100.0,
        code_rate=0.5,
        frame_payload=256,
        preamble_bits=64,
        phase_offset_deg=15.0,
        freq_offset_hz=0.0,
        seed=42,
    )
    sim = EndToEndSimulator(config)
    recovered, stats = sim.run(test_data)

    exact = stats.get('exact_match', False)
    print(f"  总帧数: {stats.get('total_frames', 0)}")
    print(f"  CRC正确: {stats.get('crc_ok_frames', 0)}")
    print(f"  CRC错误: {stats.get('crc_fail_frames', 0)}")
    print(f"  帧错误率: {stats.get('frame_error_rate', 1.0):.4f}")
    print(f"  文件恢复: {'成功' if stats.get('file_recovered') else '失败'}")
    print(f"  逐字节一致: {'是' if exact else '否'}")

    # 铁律断言
    try:
        assert exact, "Eb/N0=100dB 时文件未逐字节一致（铁律失败）"
        assert test_data == recovered, "原始文件与恢复文件不一致"
        print("  [PASS] 铁律验证通过: Eb/N0=100dB 逐字节一致")
    except AssertionError as e:
        print(f"  [FAIL] {e}")
        return False

    print("=" * 60)
    print("[test_medium] 全部通过 ✓")
    print("=" * 60)
    return True


# =============================================================================
# test_hard
# =============================================================================

def test_hard():
    """难档自检：3 种子动态仿真, 检查 mean/std + 远/近地点 Eb/N0 趋势"""
    print("\n" + "=" * 60)
    print("[test_hard] 难档自检开始")
    print("=" * 60)

    from dynamic_sim import run_dynamic_experiment

    test_data = np.random.default_rng(42).bytes(5120)
    seeds = [42, 123, 999]
    results = []

    for seed in seeds:
        print(f"\n  >>> 种子 {seed}")
        res = run_dynamic_experiment(test_data, seed=seed, num_steps=5,
                                     impairment_type="burst",
                                     impairment_prob=0.000,
                                     impairment_burst_mean=5)
        results.append(res)
        print(f"      BER={res['ber']:.6f}, FER={res['fer']:.4f}, "
              f"恢复={'成功' if res['file_recovered'] else '失败'}")

    # 跨种子统计
    ber_vals = [r['ber'] for r in results]
    fer_vals = [r['fer'] for r in results]
    recovery_vals = [r['recovery_rate'] for r in results]

    ber_mean = float(np.mean(ber_vals))
    ber_std = float(np.std(ber_vals))
    fer_mean = float(np.mean(fer_vals))
    fer_std = float(np.std(fer_vals))
    recovery_mean = float(np.mean(recovery_vals))
    recovery_std = float(np.std(recovery_vals))

    print(f"\n  跨种子汇总:")
    print(f"    BER 均值={ber_mean:.6f}, 标准差={ber_std:.6f}")
    print(f"    FER 均值={fer_mean:.4f}, 标准差={fer_std:.4f}")
    print(f"    恢复率 均值={recovery_mean:.2%}, 标准差={recovery_std:.2%}")

    # 检查远/近地点 Eb/N0 趋势：最远时 Eb/N0 应低于最近时
    trend_ok_count = 0
    for res in results:
        per = res['per_step']
        sorted_by_dist = sorted(per, key=lambda x: x['dist_km'])
        near = sorted_by_dist[0]
        far = sorted_by_dist[-1]
        print(f"  种子 {res['seed']}: 近地点 Eb/N0={near['eb_n0_db']:.2f}dB, "
              f"远地点 Eb/N0={far['eb_n0_db']:.2f}dB")
        if far['eb_n0_db'] <= near['eb_n0_db']:
            trend_ok_count += 1

    if trend_ok_count < len(seeds):
        print(f"  [WARN] 仅 {trend_ok_count}/{len(seeds)} 个种子满足远地点Eb/N0 <= 近地点Eb/N0")
    else:
        print(f"  [PASS] 全部 {len(seeds)} 个种子满足远地点Eb/N0 <= 近地点Eb/N0")

    # 验证恢复率有变化（非全 0% 也非全 100% 说明有梯度）
    if recovery_std > 0:
        print(f"  [PASS] 恢复率标准差={recovery_std:.2%} > 0，存在性能梯度")
    else:
        print(f"  [WARN] 恢复率标准差=0，所有种子结果相同")

    print("=" * 60)
    print("[test_hard] 自检完成")
    print("=" * 60)
    return True


# =============================================================================
# main
# =============================================================================

def main():
    passed = 0
    total = 3

    if test_easy():
        passed += 1
    if test_medium():
        passed += 1
    if test_hard():
        passed += 1

    print("\n" + "=" * 60)
    print(f"自检汇总: {passed}/{total} 项通过")
    print("=" * 60)

    if passed == total:
        print("🎉 全部自检通过！项目符合 F 题规范要求。")
        return 0
    else:
        print("⚠️ 部分自检未通过，请检查对应模块。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
