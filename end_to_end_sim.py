"""
端到端通信仿真主程序（中档）—— F题规范版

运行链路条件下的端到端仿真：
  1. 理想无噪声基准（Eb/N0 = 100 dB）
  2-6. 五个真实卫星通信系统场景（由链路预算计算 Eb/N0，含 Starlink）
  1. 理想无噪声基准（Eb/N0 = 100 dB）
  2-5. 四个真实卫星通信系统场景（由链路预算计算 Eb/N0）

规范要求：
  - Eb/N0=100dB 时必须与原文件逐字节一致，否则抛出 AssertionError
  - 所有随机环节接收 seed 参数，确保结果可重复
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any

from comm_core import (
    SimulationConfig, EndToEndSimulator,
    bpsk_modulate, bpsk_demodulate, compensate_phase_with_sync_word,
    build_frame
)
from link_budget import compute_link_budget, get_real_link_scenarios


def create_test_file(size_bytes: int = 1024, seed: int = 42) -> bytes:
    """生成测试文件。规范要求：1KB随机二进制文件。"""
    rng = np.random.default_rng(seed)
    return rng.bytes(size_bytes)


def run_single_condition(eb_n0_db: float, test_data: bytes, label: str,
                         phase_deg: float = 15.0, freq_hz: float = 0.0,
                         seed: int = 42) -> Dict[str, Any]:
    """在单一 Eb/N0 下运行仿真。"""
    print(f"\n>>> 运行条件: {label} (Eb/N0 = {eb_n0_db:.2f} dB)")

    config = SimulationConfig(
        eb_n0_db=eb_n0_db,
        code_rate=0.5,
        frame_payload=256,
        preamble_bits=64,
        phase_offset_deg=phase_deg,
        freq_offset_hz=freq_hz,
        seed=seed
    )

    sim = EndToEndSimulator(config)
    recovered, stats = sim.run(test_data)

    # 精确计算编码比特误码率（BER）
    tx_signal = sim.transmit(test_data)
    rx_signal = sim.channel(tx_signal)

    sync_word_symbols = sim.sync_word_symbols
    compensated, _ = compensate_phase_with_sync_word(rx_signal, sync_word_symbols)
    data_signal = compensated[len(sync_word_symbols):]
    demod_bits = bpsk_demodulate(data_signal)

    compressed = sim._compress(test_data)
    frames = []
    seq = 0
    for i in range(0, len(compressed), config.frame_payload):
        frames.append(build_frame(seq, compressed[i:i + config.frame_payload]))
        seq += 1
    raw_bytes = b''.join(frames)
    bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8)).astype(np.int8)
    encoded_ref = sim.encoder.encode_with_tail(bits)

    min_len = min(len(demod_bits), len(encoded_ref))
    bit_errors = int(np.sum(demod_bits[:min_len] != encoded_ref[:min_len]))
    bit_error_rate = bit_errors / max(min_len, 1)

    result = {
        'condition': label,
        'eb_n0_db': eb_n0_db,
        'phase_offset_deg': phase_deg,
        'freq_offset_hz': freq_hz,
        'total_frames': stats['total_frames'],
        'crc_ok_frames': stats['crc_ok_frames'],
        'crc_fail_frames': stats['crc_fail_frames'],
        'frame_error_rate': stats['frame_error_rate'],
        'bit_error_rate': bit_error_rate,
        'file_recovered': stats['file_recovered'],
        'exact_match': stats.get('exact_match', False),
        'byte_error_rate': stats.get('byte_error_rate', 1.0),
        'estimated_phase_deg': stats.get('estimated_phase_deg', 0.0),
    }

    print(f"    总帧数: {result['total_frames']}, CRC正确: {result['crc_ok_frames']}, CRC错误: {result['crc_fail_frames']}")
    print(f"    帧错误率 (FER): {result['frame_error_rate']:.4f}")
    print(f"    比特误码率 (BER): {result['bit_error_rate']:.6f}")
    print(f"    文件恢复: {'成功' if result['file_recovered'] else '失败'}")
    print(f"    逐字节一致: {'是' if result['exact_match'] else '否'}")
    print(f"    字节误码率: {result['byte_error_rate']:.6f}")
    print(f"    估计相位偏差: {result['estimated_phase_deg']:.2f} deg")

    # 铁律：Eb/N0=100dB 时必须逐字节一致
    if eb_n0_db >= 100.0:
        assert result['exact_match'], f"AssertionError: Eb/N0={eb_n0_db}dB 时文件未逐字节一致！"
        print(f"    [铁律验证] Eb/N0=100dB 逐字节一致: 通过")

    return result


def main():
    print("=" * 70)
    print("星地通信端到端仿真（中档）")
    print("=" * 70)

    # 规范要求：1KB 随机二进制文件
    test_file = create_test_file(size_bytes=1024, seed=42)
    test_path = Path(__file__).parent / "test_data" / "test_file.bin"
    test_path.parent.mkdir(exist_ok=True)
    test_path.write_bytes(test_file)
    print(f"测试文件已生成: {test_path} ({len(test_file)} bytes)")

    all_results = []

    # 1. 无噪声基准（铁律验证）
    res0 = run_single_condition(100.0, test_file, "理想无噪声基准",
                                phase_deg=0.0, freq_hz=0.0, seed=42)
    all_results.append(res0)

    # 2-6. 五个真实场景：先链路预算计算 Eb/N0，再运行端到端仿真
    real_scenarios = get_real_link_scenarios()
    phase_map = {
        'LEO S频段通信': 15.0,
        'GEO Ka频段高通量': 20.0,
        'GEO Ku DTH TV': 10.0,
        '深空 X频段探测': 25.0,
        'Starlink Ku下行（参考）': 10.0,
    }
    real_scenarios = get_real_link_scenarios()
    phase_map = {
        'LEO S频段通信': 15.0,
        'GEO Ka频段高通量': 20.0,
        'GEO Ku DTH TV': 10.0,
        '深空 X频段探测': 25.0,
    }
    seed_base = 100

    for idx, scenario in enumerate(real_scenarios):
        name = scenario['name']
        lb_input = scenario['input']

        # 链路预算计算 Eb/N0
        lb_result = compute_link_budget(lb_input)
        eb_n0_db = lb_result['EbN0_actual_dB']

        phase_deg = phase_map.get(name, 15.0)
        seed = seed_base + idx

        res = run_single_condition(eb_n0_db, test_file, name,
                                   phase_deg=phase_deg, freq_hz=0.0, seed=seed)
        all_results.append(res)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "end_to_end_results.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {out_path}")

    print("\n" + "=" * 70)
    print("汇总对比")
    print("=" * 70)
    for r in all_results:
        print(f"{r['condition']:18s} | Eb/N0={r['eb_n0_db']:7.2f} dB | "
              f"BER={r['bit_error_rate']:.6f} | FER={r['frame_error_rate']:.4f} | "
              f"恢复={'Y' if r['file_recovered'] else 'N'} | 一致={'Y' if r['exact_match'] else 'N'}")


if __name__ == "__main__":
    main()
