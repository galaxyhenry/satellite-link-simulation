"""
通信核心模块（F题规范版）

规范要求：
  - 比特流：np.ndarray, dtype=np.int8, 值严格 0 或 1
  - 调制符号流：np.ndarray, dtype=np.complex128, 平均功率归一化为 1.0
  - 载波同步：同步字已知理想符号与接收符号共轭相乘，取平均相位补偿
  - 卷积码：K=7, R=1/2, 多项式 (0o171, 0o133)
  - CRC-16-CCITT
  - 帧结构：[同步字 4B: 0x1ACFFC1D] + [序号 2B] + [长度 2B] + [CRC 2B] + [数据]
"""

import struct
import zlib
import math
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


# =============================================================================
# 1. 卷积码编码器 (K=7, R=1/2)
# =============================================================================

class ConvolutionalEncoder:
    """
    标准 NASA/CCSDS 卷积码编码器。
    约束长度 K=7，码率 1/2，生成多项式:
        G1 = 171 (oct) = 0b1111001
        G2 = 133 (oct) = 0b1011011
    """
    def __init__(self, constraint_length: int = 7,
                 generator_polynomials: Tuple[int, ...] = (0o171, 0o133)):
        self.K = constraint_length
        self.generators = generator_polynomials
        self.num_outputs = len(generator_polynomials)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """对输入比特序列进行卷积编码，返回编码后比特 (np.int8)。"""
        bits = np.asarray(bits, dtype=np.int8)
        if not np.all(np.isin(bits, [0, 1])):
            raise ValueError("输入比特必须为 0 或 1")

        n = len(bits)
        out = np.zeros(n * self.num_outputs, dtype=np.int8)
        state = 0
        idx = 0
        mask_km1 = (1 << (self.K - 1)) - 1
        for b in bits:
            reg = (int(b) << (self.K - 1)) | state
            for g in self.generators:
                parity = bin(reg & g).count('1') & 1
                out[idx] = parity
                idx += 1
            state = ((state >> 1) | (int(b) << (self.K - 2))) & mask_km1
        return out

    def encode_with_tail(self, bits: np.ndarray) -> np.ndarray:
        """编码并追加 K-1 个尾比特使编码器回到零状态。"""
        bits = np.asarray(bits, dtype=np.int8)
        tail = np.zeros(self.K - 1, dtype=np.int8)
        bits_with_tail = np.concatenate([bits, tail])
        return self.encode(bits_with_tail)


# =============================================================================
# 2. Viterbi 译码器（硬判决）
# =============================================================================

class ViterbiDecoder:
    """硬判决 Viterbi 译码器。"""
    def __init__(self, constraint_length: int = 7,
                 generator_polynomials: Tuple[int, ...] = (0o171, 0o133)):
        self.K = constraint_length
        self.generators = generator_polynomials
        self.num_outputs = len(generator_polynomials)
        self.num_states = 1 << (self.K - 1)
        self.mask_km1 = self.num_states - 1

        self.outputs: List[List[Tuple[int, ...]]] = []
        self.next_state: List[List[int]] = []

        for s in range(self.num_states):
            out_row = []
            ns_row = []
            for inp in (0, 1):
                ns = ((s >> 1) | (inp << (self.K - 2))) & self.mask_km1
                ns_row.append(ns)
                reg = (inp << (self.K - 1)) | s
                codeword = []
                for g in self.generators:
                    parity = bin(reg & g).count('1') & 1
                    codeword.append(parity)
                out_row.append(tuple(codeword))
            self.outputs.append(out_row)
            self.next_state.append(ns_row)

    def decode(self, received: np.ndarray) -> np.ndarray:
        """对硬判决接收序列进行 Viterbi 译码，自动截断尾比特。"""
        received = np.asarray(received, dtype=np.int8)
        num_symbols = len(received) // self.num_outputs
        if len(received) % self.num_outputs != 0:
            num_symbols = len(received) // self.num_outputs
            received = received[:num_symbols * self.num_outputs]

        INF = 1e9
        path_metrics = np.full(self.num_states, INF, dtype=float)
        path_metrics[0] = 0.0
        traceback: List[List[Tuple[int, int]]] = []

        for t in range(num_symbols):
            sym = received[t * self.num_outputs:(t + 1) * self.num_outputs]
            new_metrics = np.full(self.num_states, INF, dtype=float)
            tb_step = [(-1, -1) for _ in range(self.num_states)]
            for s in range(self.num_states):
                if path_metrics[s] >= INF:
                    continue
                for inp in (0, 1):
                    ns = self.next_state[s][inp]
                    out_bits = self.outputs[s][inp]
                    dist = sum(int(sym[i] != out_bits[i]) for i in range(self.num_outputs))
                    new_cost = path_metrics[s] + dist
                    if new_cost < new_metrics[ns]:
                        new_metrics[ns] = new_cost
                        tb_step[ns] = (s, inp)
            path_metrics = new_metrics
            traceback.append(tb_step)

        best_state = 0
        decoded_bits = []
        for t in range(len(traceback) - 1, -1, -1):
            prev_state, inp = traceback[t][best_state]
            if prev_state == -1:
                best_state = int(np.argmin(path_metrics))
                prev_state, inp = traceback[t][best_state]
            decoded_bits.append(inp)
            best_state = prev_state

        decoded_bits.reverse()
        n_tail = self.K - 1
        if len(decoded_bits) > n_tail:
            return np.array(decoded_bits[:-n_tail], dtype=np.int8)
        return np.array(decoded_bits, dtype=np.int8)


# =============================================================================
# 3. CRC-16-CCITT
# =============================================================================

CRC16_CCITT_POLY = 0x1021
CRC16_CCITT_INIT = 0xFFFF

def crc16_ccitt(data: bytes) -> int:
    crc = CRC16_CCITT_INIT
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ CRC16_CCITT_POLY
            else:
                crc <<= 1
        crc &= 0xFFFF
    return crc


def crc16_ccitt_bytes(data: bytes) -> bytes:
    return struct.pack(">H", crc16_ccitt(data))


def verify_crc16(data: bytes, crc_bytes: bytes) -> bool:
    expected = crc16_ccitt(data)
    actual = struct.unpack(">H", crc_bytes)[0]
    return expected == actual


# =============================================================================
# 4. 帧封装 / 解封装（滑动相关检测）
# =============================================================================

SYNC_WORD = b'\x1A\xCF\xFC\x1D'  # 4字节同步字
SYNC_WORD_BITS = np.unpackbits(np.frombuffer(SYNC_WORD, dtype=np.uint8)).astype(np.int8)
MAX_PAYLOAD = 512


def build_frame(seq: int, payload: bytes) -> bytes:
    """构建一帧: [同步字 4B] + [序号 2B] + [长度 2B] + [CRC 2B] + [数据]"""
    length = len(payload)
    header_without_crc = struct.pack(">HH", seq & 0xFFFF, length & 0xFFFF)
    crc = crc16_ccitt(header_without_crc + payload)
    crc_bytes = struct.pack(">H", crc)
    return SYNC_WORD + header_without_crc + crc_bytes + payload


def parse_frames(bitstream: np.ndarray) -> List[Tuple[int, bytes, bool]]:
    """从比特流中解析帧，使用同步字滑动检测进行帧对齐。"""
    bitstream = np.asarray(bitstream, dtype=np.int8)
    results = []
    sync_len = len(SYNC_WORD_BITS)
    i = 0
    n = len(bitstream)
    while i <= n - sync_len:
        if np.array_equal(bitstream[i:i + sync_len], SYNC_WORD_BITS):
            header_start = i + sync_len
            if header_start + 32 > n:
                break
            header_bits = bitstream[header_start:header_start + 32]
            header_bytes = np.packbits(header_bits)
            seq = struct.unpack(">H", header_bytes[0:2].tobytes())[0]
            length = struct.unpack(">H", header_bytes[2:4].tobytes())[0]
            if length > MAX_PAYLOAD * 2:
                i += 1
                continue
            frame_end = header_start + 32 + 16 + length * 8
            if frame_end > n:
                break
            crc_bits = bitstream[header_start + 32:header_start + 48]
            data_bits = bitstream[header_start + 48:frame_end]
            crc_bytes = np.packbits(crc_bits).tobytes()
            payload_bytes = np.packbits(data_bits).tobytes()
            header_without_crc = header_bytes[0:4].tobytes()
            crc_ok = verify_crc16(header_without_crc + payload_bytes, crc_bytes)
            results.append((seq, payload_bytes, crc_ok))
            i = frame_end
        else:
            i += 1
    return results


# =============================================================================
# 5. BPSK 调制 / 解调（复基带等效，功率归一化）
# =============================================================================

def bpsk_modulate(bits: np.ndarray) -> np.ndarray:
    """
    BPSK 调制: 0 -> +1, 1 -> -1 (复基带)
    返回 np.complex128，平均功率归一化为 1.0。
    """
    bits = np.asarray(bits, dtype=np.int8)
    if not np.all(np.isin(bits, [0, 1])):
        raise ValueError("输入比特必须为 0 或 1")
    # 0 -> +1, 1 -> -1
    symbols = 1.0 - 2.0 * bits.astype(np.float64)
    # 平均功率: E[|s|^2] = E[s^2] = 1 (因为 s 是 +/-1)
    # 已经是归一化的
    return symbols.astype(np.complex128)


def bpsk_demodulate(symbols: np.ndarray) -> np.ndarray:
    """硬判决 BPSK 解调: Re(s) > 0 -> 0, else -> 1"""
    symbols = np.asarray(symbols)
    return (np.real(symbols) < 0).astype(np.int8)


# =============================================================================
# 6. AWGN 信道
# =============================================================================

def awgn_channel(symbols: np.ndarray, eb_n0_db: float, code_rate: float = 1.0,
                 seed: Optional[int] = None) -> np.ndarray:
    """
    添加 AWGN 噪声。
    对于 BPSK，符号能量 Es = 1 (已归一化)。
    noise_var = 1 / (2 * Eb/N0_linear * code_rate)
    """
    symbols = np.asarray(symbols, dtype=np.complex128)
    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    es_n0_linear = eb_n0_linear * code_rate
    noise_var = 1.0 / (2.0 * es_n0_linear)

    rng = np.random.default_rng(seed)
    noise = np.sqrt(noise_var) * (rng.standard_normal(len(symbols)) + 1j * rng.standard_normal(len(symbols)))
    return symbols + noise.astype(np.complex128)


# =============================================================================
# 7. 载波同步（同步字相位补偿）
# =============================================================================

def generate_sync_word_symbols() -> np.ndarray:
    """
    生成同步字对应的已知理想 BPSK 符号。
    同步字 0x1ACFFC1D 的每个字节拆成8位，0->+1, 1->-1。
    """
    bits = np.unpackbits(np.frombuffer(SYNC_WORD, dtype=np.uint8)).astype(np.int8)
    return bpsk_modulate(bits)


def add_carrier_impairment(symbols: np.ndarray,
                           phase_offset_rad: float = 0.0,
                           freq_offset_hz: float = 0.0,
                           sample_rate: float = 1.0) -> np.ndarray:
    """在复基带信号上添加载波相位/频率偏差。"""
    symbols = np.asarray(symbols, dtype=np.complex128)
    n = len(symbols)
    t = np.arange(n) / sample_rate
    return symbols * np.exp(1j * (phase_offset_rad + 2 * np.pi * freq_offset_hz * t))


def compensate_phase_with_sync_word(received: np.ndarray,
                                    sync_word_symbols: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    使用同步字进行载波相位补偿。
    规范要求：同步字的已知理想符号与接收符号做共轭相乘，取平均相位。

    具体步骤：
      1. 在接收信号中查找同步字位置（滑动相关）
      2. 用同步字对应的接收符号与理想符号共轭相乘
      3. 取平均相位作为估计相位
      4. 补偿整个信号
    """
    received = np.asarray(received, dtype=np.complex128)
    sync_len = len(sync_word_symbols)
    n = len(received)

    # 查找同步字位置（通过最大化相关能量）
    best_corr = 0.0
    best_idx = 0
    for i in range(n - sync_len + 1):
        segment = received[i:i + sync_len]
        # 相关值: sum(segment * conj(ideal))
        corr = np.abs(np.sum(segment * np.conj(sync_word_symbols)))
        if corr > best_corr:
            best_corr = corr
            best_idx = i

    # 用最佳匹配位置的同步字估计相位
    r_sync = received[best_idx:best_idx + sync_len]
    # 共轭相乘后取平均相位
    products = r_sync * np.conj(sync_word_symbols)
    est_phase = np.angle(np.mean(products))

    # 补偿整个信号
    compensated = received * np.exp(-1j * est_phase)
    return compensated, est_phase


# =============================================================================
# 8. 扰动注入器 (ImpairmentInjector)
# =============================================================================

class ImpairmentInjector:
    """信道扰动注入器：突发误码和短时衰落。"""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def burst_error(self, symbols: np.ndarray, prob: float = 0.1,
                    burst_len_mean: int = 20) -> np.ndarray:
        """
        突发误码：以概率 prob 触发突发段，段内随机翻转符号相位。
        """
        symbols = np.asarray(symbols, dtype=np.complex128)
        out = symbols.copy()
        n = len(symbols)
        i = 0
        while i < n:
            if self.rng.random() < prob:
                blen = int(self.rng.exponential(burst_len_mean)) + 1
                end = min(i + blen, n)
                flip_ratio = self.rng.uniform(0.3, 0.7)
                mask = self.rng.random(end - i) < flip_ratio
                out[i:end][mask] *= -1
                i = end
            else:
                i += 1
        return out

    def fading_db(self, symbols: np.ndarray, attenuation_db: float = 3.0) -> np.ndarray:
        """
        短时衰落：在时域上乘以衰减系数 10^(-attenuation/20)。
        """
        symbols = np.asarray(symbols, dtype=np.complex128)
        factor = 10.0 ** (-attenuation_db / 20.0)
        return symbols * factor


# =============================================================================
# 9. 端到端流程封装
# =============================================================================

@dataclass
class SimulationConfig:
    eb_n0_db: float = 10.0
    code_rate: float = 0.5
    frame_payload: int = 256
    preamble_bits: int = 64
    phase_offset_deg: float = 15.0
    freq_offset_hz: float = 0.0
    seed: Optional[int] = None


class EndToEndSimulator:
    """
    端到端通信仿真器:
    文件 -> 压缩 -> 分包 -> CRC -> 卷积编码 -> BPSK + 同步字 -> AWGN ->
    相位补偿 -> 解调 -> 帧同步 -> Viterbi -> CRC检错 -> 重组 -> 解压
    """

    def __init__(self, config: SimulationConfig):
        self.cfg = config
        self.encoder = ConvolutionalEncoder()
        self.decoder = ViterbiDecoder()
        self.sync_word_symbols = generate_sync_word_symbols()
        if config.seed is not None:
            np.random.seed(config.seed)

    def _compress(self, data: bytes) -> bytes:
        return zlib.compress(data)

    def _decompress(self, data: bytes) -> bytes:
        return zlib.decompress(data)

    def transmit(self, file_bytes: bytes) -> np.ndarray:
        """发送端完整处理，返回复基带采样序列。"""
        compressed = self._compress(file_bytes)
        payload_size = self.cfg.frame_payload
        frames = []
        seq = 0
        for i in range(0, len(compressed), payload_size):
            chunk = compressed[i:i + payload_size]
            frames.append(build_frame(seq, chunk))
            seq += 1
        raw_bytes = b''.join(frames)
        bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8)).astype(np.int8)
        encoded = self.encoder.encode_with_tail(bits)
        symbols = bpsk_modulate(encoded)
        # 前导：同步字符号（用于相位补偿）
        preamble_symbols = self.sync_word_symbols
        return np.concatenate([preamble_symbols, symbols])

    def channel(self, tx_signal: np.ndarray) -> np.ndarray:
        """通过 AWGN 信道并添加载波偏差。"""
        impaired = add_carrier_impairment(
            tx_signal,
            phase_offset_rad=math.radians(self.cfg.phase_offset_deg),
            freq_offset_hz=self.cfg.freq_offset_hz,
            sample_rate=1.0
        )
        return awgn_channel(impaired, self.cfg.eb_n0_db, self.cfg.code_rate,
                           seed=self.cfg.seed)

    def receive(self, rx_signal: np.ndarray) -> Tuple[Optional[bytes], Dict[str, Any]]:
        """接收端完整处理。"""
        stats = {
            'total_frames': 0,
            'crc_ok_frames': 0,
            'crc_fail_frames': 0,
            'frame_error_rate': 0.0,
            'file_recovered': False,
        }

        sync_len = len(self.sync_word_symbols)
        if len(rx_signal) <= sync_len:
            return None, stats

        # 1. 相位补偿（使用同步字）
        compensated, est_phase = compensate_phase_with_sync_word(
            rx_signal, self.sync_word_symbols
        )
        stats['estimated_phase_deg'] = math.degrees(est_phase)

        # 2. 去掉同步字前导，取数据部分
        data_signal = compensated[sync_len:]

        # 3. BPSK 解调
        demod_bits = bpsk_demodulate(data_signal)

        # 4. Viterbi 译码
        decoded_bits = self.decoder.decode(demod_bits)

        # 5. 补齐到8的倍数
        pad_len = (8 - (len(decoded_bits) % 8)) % 8
        if pad_len:
            decoded_bits = np.concatenate([decoded_bits, np.zeros(pad_len, dtype=np.int8)])

        # 6. 帧解析
        frames_info = parse_frames(decoded_bits)
        stats['total_frames'] = len(frames_info)
        stats['crc_ok_frames'] = sum(1 for _, _, ok in frames_info if ok)
        stats['crc_fail_frames'] = sum(1 for _, _, ok in frames_info if not ok)
        if stats['total_frames'] > 0:
            stats['frame_error_rate'] = stats['crc_fail_frames'] / stats['total_frames']

        # 7. 重组数据
        valid_frames = [(seq, payload) for seq, payload, ok in frames_info if ok]
        valid_frames.sort(key=lambda x: x[0])
        if not valid_frames:
            return None, stats

        compressed_recovered = b''.join(payload for _, payload in valid_frames)
        try:
            recovered = self._decompress(compressed_recovered)
            stats['file_recovered'] = True
        except Exception:
            recovered = None
            stats['file_recovered'] = False

        return recovered, stats

    def run(self, file_bytes: bytes) -> Tuple[Optional[bytes], Dict[str, Any]]:
        """完整端到端一次运行。"""
        tx = self.transmit(file_bytes)
        rx = self.channel(tx)
        recovered, stats = self.receive(rx)

        if recovered is not None:
            min_len = min(len(file_bytes), len(recovered))
            diff_bytes = sum(1 for i in range(min_len) if file_bytes[i] != recovered[i])
            total_bytes = len(file_bytes)
            stats['byte_errors'] = diff_bytes + abs(len(file_bytes) - len(recovered))
            stats['byte_error_rate'] = stats['byte_errors'] / max(total_bytes, 1)
            stats['exact_match'] = (file_bytes == recovered)
        else:
            stats['byte_errors'] = len(file_bytes)
            stats['byte_error_rate'] = 1.0
            stats['exact_match'] = False

        return recovered, stats
