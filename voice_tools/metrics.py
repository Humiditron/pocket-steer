"""Self-contained local ($0.00) DSP, acoustic, ECAPA-TDNN, and UTMOS metrics for voice tuning."""

from __future__ import annotations

import importlib.util
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

SAMPLE_RATE_HZ = 24000
BS1770_ABS_GATE_LKFS = -70.0
BS1770_REL_GATE_LU = -10.0

# ITU-R BS.1770-4 bilinear K-weighting table @ 24 kHz (matches SPEC-DSP-VOCAL-002)
K_WEIGHT_24K = (
    np.array([1.48790022096228, -2.24620546814114, 0.90490912324644]),
    np.array([1.0, -1.39023460519282, 0.53683848126040]),
    np.array([1.0, -2.0, 1.0]),
    np.array([1.0, -1.98014412622893, 0.98024281785928]),
)


@dataclass(frozen=True)
class DspTelemetry:
    clip_id: str
    duration_s: float
    lufs_i: float
    true_peak_dbtp: float


@dataclass(frozen=True)
class AcousticMetrics:
    mfcc_cosine_sim: float
    mcd_db: float
    f0_median_hz: float


def read_wav_mono_f32(path: Path) -> tuple[int, np.ndarray]:
    """Read a 16-bit, 24-bit, or 32-bit PCM/float WAV as mono float32 in [-1, 1]."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32")
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        return int(sr), arr.reshape(-1)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return int(sr), arr.reshape(-1)


def compute_bs1770_lufs(x: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770-4 gated K-weighted integrated loudness (LUFS) at 24 kHz."""
    if sr != SAMPLE_RATE_HZ:
        raise ValueError(f"BS.1770-4 K-weighting table expects {SAMPLE_RATE_HZ} Hz, got {sr} Hz")
    sig = np.asarray(x, dtype=np.float64).reshape(-1)
    if sig.size == 0:
        return -math.inf
    b1, a1, b2, a2 = K_WEIGHT_24K
    y = lfilter(b2, a2, lfilter(b1, a1, sig))
    blk = int(round(0.4 * sr))
    hop = int(round(0.1 * sr))
    eps = 1e-12
    if len(y) < blk:
        z_s = float(np.mean(y * y))
        return -math.inf if z_s <= eps else float(-0.691 + 10.0 * math.log10(z_s))
    z = np.array(
        [float(np.mean(y[i : i + blk] ** 2)) for i in range(0, len(y) - blk + 1, hop)],
        dtype=np.float64,
    )
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, eps))
    z_abs = z[l_blk > BS1770_ABS_GATE_LKFS]
    if z_abs.size == 0:
        return -math.inf
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z_abs))) + BS1770_REL_GATE_LU
    z_rel = z[l_blk > max(BS1770_ABS_GATE_LKFS, gamma_r)]
    if z_rel.size == 0:
        return -math.inf
    return float(-0.691 + 10.0 * math.log10(float(np.mean(z_rel))))


def true_peak_4x_dbtp(x: np.ndarray) -> float:
    """Compute 4x FFT-oversampled true peak in dBTP."""
    n = len(x)
    if n < 8:
        return float(20.0 * math.log10(float(np.max(np.abs(x))) + 1e-12))
    chunk = 4096
    peak = float(np.max(np.abs(x)))
    for start in range(0, n, chunk):
        seg = x[start : start + chunk].astype(np.float64)
        m = len(seg)
        if m < 8:
            continue
        spec = np.fft.rfft(seg)
        up_spec = np.zeros(m * 2 + 1, dtype=np.complex128)
        up_spec[: len(spec)] = spec * 4.0
        up = np.fft.irfft(up_spec, n=m * 4)
        p = float(np.max(np.abs(up)))
        if p > peak:
            peak = p
    return float(20.0 * math.log10(peak + 1e-12))


def compute_dsp_telemetry(wav_path: Path, clip_id: str) -> DspTelemetry:
    """Compute duration, ITU-R BS.1770-4 LUFS, and 4x true peak (dBTP)."""
    sr, x = read_wav_mono_f32(wav_path)
    if sr != SAMPLE_RATE_HZ:
        raise ValueError(f"{clip_id}: expected {SAMPLE_RATE_HZ} Hz, got {sr} Hz")
    x64 = x.astype(np.float64)
    dur_s = len(x64) / float(sr)
    lufs_raw = compute_bs1770_lufs(x64, sr)
    lufs_i = lufs_raw if math.isfinite(lufs_raw) else -120.0
    tp = true_peak_4x_dbtp(x)
    return DspTelemetry(
        clip_id=clip_id,
        duration_s=round(dur_s, 3),
        lufs_i=round(lufs_i, 3),
        true_peak_dbtp=round(tp, 3),
    )


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 40,
    f_min: float = 80.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(min(f_max, 0.5 * sr)), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mels], dtype=np.float64)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, fb.shape[1])):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, fb.shape[1])):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def _extract_active_mfcc_mean(x: np.ndarray, sr: int, n_mfcc: int = 20) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    win_len = max(16, int(round(0.025 * sr)))
    hop = max(8, int(round(0.010 * sr)))
    n_fft = 1
    while n_fft < win_len:
        n_fft *= 2
    if len(x64) < win_len:
        x64 = np.pad(x64, (0, win_len - len(x64)))
    frames = np.lib.stride_tricks.sliding_window_view(x64, win_len)[::hop]
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12)
    active = frames[rms_db > -45.0]
    if active.shape[0] == 0:
        active = frames
    window = np.hanning(win_len)
    power = np.abs(np.fft.rfft(active * window, n=n_fft, axis=1)) ** 2
    fb = _build_mel_filterbank(sr, n_fft, n_mels=40, f_min=80.0, f_max=8000.0)
    mel_energy = np.maximum(power @ fb.T, 1e-12)
    mfccs = dct(np.log(mel_energy), type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return np.mean(mfccs, axis=0)


def _estimate_f0_median_hz(x: np.ndarray, sr: int, f_min: float = 70.0, f_max: float = 450.0) -> float:
    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    win_len = max(64, int(round(0.032 * sr)))
    hop = max(32, int(round(0.010 * sr)))
    lag_min = max(1, int(round(sr / f_max)))
    lag_max = min(win_len - 1, int(round(sr / f_min)))
    if len(x64) < win_len or lag_max <= lag_min:
        return 0.0
    f0s: list[float] = []
    for start in range(0, len(x64) - win_len + 1, hop):
        frame = x64[start : start + win_len]
        frame = frame - np.mean(frame)
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms <= 10.0 ** (-45.0 / 20.0):
            continue
        corr = np.correlate(frame, frame, mode="full")[win_len - 1 :]
        if corr[0] <= 1e-12:
            continue
        search = corr[lag_min : lag_max + 1]
        peak_idx = int(np.argmax(search))
        peak_norm = float(search[peak_idx] / corr[0])
        if peak_norm >= 0.35:
            f0s.append(float(sr) / float(lag_min + peak_idx))
    if not f0s:
        return 0.0
    return float(np.median(f0s))


def compute_acoustic_similarity(cand_wav: Path, ref_wav: Path) -> AcousticMetrics:
    """Compute MFCC cosine similarity, MCD (dB), and candidate median F0 (Hz)."""
    sr_c, x_c = read_wav_mono_f32(cand_wav)
    sr_r, x_r = read_wav_mono_f32(ref_wav)
    if sr_c != sr_r:
        raise ValueError(f"Sample rate mismatch: {cand_wav} ({sr_c}) vs {ref_wav} ({sr_r})")
    mfcc_c = _extract_active_mfcc_mean(x_c, sr_c, n_mfcc=20)[1:]
    mfcc_r = _extract_active_mfcc_mean(x_r, sr_r, n_mfcc=20)[1:]
    denom = float(np.linalg.norm(mfcc_c) * np.linalg.norm(mfcc_r))
    cos_sim = float(np.dot(mfcc_c, mfcc_r) / denom) if denom > 1e-12 else 0.0
    mcd_db = float((10.0 * math.sqrt(2.0) / math.log(10.0)) * np.linalg.norm(mfcc_c - mfcc_r))
    f0_med = _estimate_f0_median_hz(x_c, sr_c)
    return AcousticMetrics(
        mfcc_cosine_sim=round(cos_sim, 4),
        mcd_db=round(mcd_db, 3),
        f0_median_hz=round(f0_med, 2),
    )


class LocalVoiceScorer:
    """Local ($0.00) ECAPA-TDNN speaker similarity + UTMOS naturalness scorer."""

    def __init__(self) -> None:
        missing = [p for p in ("speechbrain", "torchaudio", "torch") if importlib.util.find_spec(p) is None]
        if missing:
            raise RuntimeError(
                f"Local CP-SAT tuning requires {', '.join(missing)} in the active Python environment."
            )
        self._ecapa: Any = None
        self._utmos: Any = None
        self._ref_ecapa_cache: dict[str, Any] = {}

    def _get_ecapa(self) -> Any:
        if self._ecapa is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            cache_dir = Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
            self._ecapa = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(cache_dir),
                local_strategy=LocalStrategy.COPY,
            )
        return self._ecapa

    def _get_utmos(self) -> Any:
        if self._utmos is None:
            import torch

            self._utmos = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            ).eval()
        return self._utmos

    def _get_ecapa_embedding(self, wav_path: Path) -> Any:
        import torch
        import torchaudio

        key = str(wav_path.resolve())
        if key not in self._ref_ecapa_cache:
            clf = self._get_ecapa()
            sr_r, x_r = read_wav_mono_f32(wav_path)
            t_r = torch.from_numpy(x_r).unsqueeze(0)
            if sr_r != 16000:
                t_r = torchaudio.functional.resample(t_r, sr_r, 16000)
            with torch.no_grad():
                self._ref_ecapa_cache[key] = clf.encode_batch(t_r).squeeze()
        return self._ref_ecapa_cache[key]

    def score_clip(
        self,
        wav_path: Path,
        ref_wav: Path | None,
        extra_ref_wav: Path | None = None,
    ) -> dict[str, float]:
        import torch
        import torchaudio

        out: dict[str, float] = {}
        sr_c, x_c = read_wav_mono_f32(wav_path)
        t_c = torch.from_numpy(x_c).unsqueeze(0)
        if sr_c != 16000:
            t_c = torchaudio.functional.resample(t_c, sr_c, 16000)

        need_primary = ref_wav is not None and ref_wav.is_file()
        need_extra = extra_ref_wav is not None and extra_ref_wav.is_file()
        if need_primary or need_extra:
            clf = self._get_ecapa()
            with torch.no_grad():
                ec = clf.encode_batch(t_c).squeeze()
                if need_primary and ref_wav is not None:
                    er = self._get_ecapa_embedding(ref_wav)
                    out["ecapa_cos_sim"] = round(
                        float(torch.nn.functional.cosine_similarity(ec, er, dim=0)), 4
                    )
                if need_extra and extra_ref_wav is not None:
                    er2 = self._get_ecapa_embedding(extra_ref_wav)
                    out["ecapa_extra_cos_sim"] = round(
                        float(torch.nn.functional.cosine_similarity(ec, er2, dim=0)), 4
                    )

        pred = self._get_utmos()
        with torch.no_grad():
            out["utmos_score"] = round(float(pred(t_c, 16000).item()), 4)
        return out
