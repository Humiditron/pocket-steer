"""Self-contained local ($0.00) DSP, acoustic, ECAPA-TDNN, and UTMOS metrics."""

__all__ = [
    "BS1770_ABS_GATE_LKFS",
    "BS1770_REL_GATE_LU",
    "K_WEIGHT_24K",
    "SAMPLE_RATE_HZ",
    "AcousticMetrics",
    "DSPTelemetry",
    "LocalVoiceScorer",
    "compute_acoustic_similarity",
    "compute_bs1770_lufs",
    "compute_dsp_telemetry",
    "read_wav_mono_f32",
    "true_peak_4x_dbtp",
]

import importlib.util
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

SAMPLE_RATE_HZ = 24000
BS1770_ABS_GATE_LKFS = -70.0
BS1770_REL_GATE_LU = -10.0

_ECAPA_SAMPLE_RATE_HZ = 16000
_MIN_FFT_CHUNK = 8
_TP_CHUNK_SIZE = 4096
_PCM16_WIDTH = 2
_PCM32_WIDTH = 4
_SILENCE_DB = -45.0
_F0_PEAK_THRESHOLD = 0.35
_EPS = 1e-12

# ITU-R BS.1770-4 bilinear K-weighting table @ 24 kHz (matches SPEC-DSP-VOCAL-002)
K_WEIGHT_24K = (
    np.array([1.48790022096228, -2.24620546814114, 0.90490912324644]),
    np.array([1.0, -1.39023460519282, 0.53683848126040]),
    np.array([1.0, -2.0, 1.0]),
    np.array([1.0, -1.98014412622893, 0.98024281785928]),
)


@dataclass(frozen=True, slots=True)
class DSPTelemetry:
    """Broadcast-grade duration, integrated loudness, and true-peak measurements."""

    clip_id: str
    duration_s: float
    lufs_i: float
    true_peak_dbtp: float


@dataclass(frozen=True, slots=True)
class AcousticMetrics:
    """Acoustic similarity and pitch summary relative to a reference clip."""

    mfcc_cosine_sim: float
    mcd_db: float
    f0_median_hz: float


def _read_wav_stdlib_f32(path: Path) -> tuple[int, np.ndarray]:
    """Read 16-bit or 32-bit PCM WAV using stdlib `wave` when `soundfile` is absent."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == _PCM16_WIDTH:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == _PCM32_WIDTH:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        msg = f"Unsupported WAV sample width {sw} in {path}"
        raise ValueError(msg)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return int(sr), arr.reshape(-1)


def read_wav_mono_f32(path: Path) -> tuple[int, np.ndarray]:
    """Read a PCM or float WAV file as mono float32 samples in [-1, 1].

    Args:
        path: Path to the WAV file.

    Returns:
        Tuple of ``(sample_rate_hz, mono_float32_array)``.

    Raises:
        ValueError: If `soundfile` is unavailable and the WAV sample width is
            unsupported.
    """
    try:
        import soundfile as sf
    except ImportError:
        return _read_wav_stdlib_f32(path)

    data, sr = sf.read(str(path), dtype="float32")
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    return int(sr), arr.reshape(-1)


def compute_bs1770_lufs(x: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770-4 gated K-weighted integrated loudness at 24 kHz.

    Args:
        x: 1-D audio waveform array.
        sr: Sample rate in Hz (must equal `SAMPLE_RATE_HZ`).

    Returns:
        Integrated loudness in LUFS, or `-math.inf` for silent input.

    Raises:
        ValueError: If `sr` does not match `SAMPLE_RATE_HZ`.
    """
    if sr != SAMPLE_RATE_HZ:
        msg = f"BS.1770-4 K-weighting table expects {SAMPLE_RATE_HZ} Hz, got {sr} Hz"
        raise ValueError(msg)
    sig = np.asarray(x, dtype=np.float64).reshape(-1)
    if sig.size == 0:
        return -math.inf

    b1, a1, b2, a2 = K_WEIGHT_24K
    y = np.asarray(lfilter(b2, a2, lfilter(b1, a1, sig)), dtype=np.float64)
    blk = round(0.4 * sr)
    hop = round(0.1 * sr)
    if len(y) < blk:
        z_s = float(np.mean(y * y))
        return -math.inf if z_s <= _EPS else float(-0.691 + 10.0 * math.log10(z_s))

    z = np.array(
        [float(np.mean(y[i : i + blk] ** 2)) for i in range(0, len(y) - blk + 1, hop)],
        dtype=np.float64,
    )
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, _EPS))
    z_abs = z[l_blk > BS1770_ABS_GATE_LKFS]
    if z_abs.size == 0:
        return -math.inf
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z_abs))) + BS1770_REL_GATE_LU
    z_rel = z[l_blk > max(BS1770_ABS_GATE_LKFS, gamma_r)]
    if z_rel.size == 0:
        return -math.inf
    return float(-0.691 + 10.0 * math.log10(float(np.mean(z_rel))))


def true_peak_4x_dbtp(x: np.ndarray) -> float:
    """Compute 4x FFT-oversampled true peak in dBTP.

    Args:
        x: 1-D audio waveform array.

    Returns:
        Estimated continuous-time true peak in dBTP.
    """
    n = len(x)
    peak = float(np.max(np.abs(x)))
    if n < _MIN_FFT_CHUNK:
        return float(20.0 * math.log10(peak + _EPS))

    for start in range(0, n, _TP_CHUNK_SIZE):
        seg = x[start : start + _TP_CHUNK_SIZE].astype(np.float64)
        m = len(seg)
        if m < _MIN_FFT_CHUNK:
            continue
        spec = np.fft.rfft(seg)
        up_spec = np.zeros(m * 2 + 1, dtype=np.complex128)
        up_spec[: len(spec)] = spec * 4.0
        up = np.fft.irfft(up_spec, n=m * 4)
        peak = max(peak, float(np.max(np.abs(up))))
    return float(20.0 * math.log10(peak + _EPS))


def compute_dsp_telemetry(wav_path: Path, clip_id: str) -> DSPTelemetry:
    """Compute duration, ITU-R BS.1770-4 LUFS, and 4x true peak for a WAV clip.

    Args:
        wav_path: Path to a 24 kHz WAV file.
        clip_id: Human-readable clip identifier for telemetry labeling.

    Returns:
        Frozen `DSPTelemetry` measurement record.

    Raises:
        ValueError: If the WAV sample rate is not 24 kHz.
    """
    sr, x = read_wav_mono_f32(wav_path)
    if sr != SAMPLE_RATE_HZ:
        msg = f"{clip_id}: expected {SAMPLE_RATE_HZ} Hz, got {sr} Hz"
        raise ValueError(msg)
    x64 = x.astype(np.float64)
    dur_s = len(x64) / float(sr)
    lufs_raw = compute_bs1770_lufs(x64, sr)
    lufs_i = lufs_raw if math.isfinite(lufs_raw) else -120.0
    tp = true_peak_4x_dbtp(x)
    return DSPTelemetry(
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
    *,
    n_mels: int = 40,
    f_min: float = 80.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    mels = np.linspace(
        _hz_to_mel(f_min),
        _hz_to_mel(min(f_max, 0.5 * sr)),
        n_mels + 2,
    )
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mels], dtype=np.float64)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    n_bins = fb.shape[1]
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(left, min(center, n_bins)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, n_bins)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def _extract_active_mfcc_mean(x: np.ndarray, sr: int, n_mfcc: int = 20) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    win_len = max(16, round(0.025 * sr))
    hop = max(8, round(0.010 * sr))
    n_fft = 1
    while n_fft < win_len:
        n_fft *= 2
    if len(x64) < win_len:
        x64 = np.pad(x64, (0, win_len - len(x64)))
    frames = np.lib.stride_tricks.sliding_window_view(x64, win_len)[::hop]
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + _EPS)
    active = frames[rms_db > _SILENCE_DB]
    if active.shape[0] == 0:
        active = frames
    window = np.hanning(win_len)
    power = np.abs(np.fft.rfft(active * window, n=n_fft, axis=1)) ** 2
    fb = _build_mel_filterbank(sr, n_fft, n_mels=40, f_min=80.0, f_max=8000.0)
    mel_energy = np.maximum(power @ fb.T, _EPS)
    mfccs = np.asarray(
        dct(np.log(mel_energy), type=2, axis=1, norm="ortho"), dtype=np.float64
    )[:, :n_mfcc]
    return np.mean(mfccs, axis=0)


def _estimate_f0_median_hz(
    x: np.ndarray,
    sr: int,
    *,
    f_min: float = 70.0,
    f_max: float = 450.0,
) -> float:
    x64 = np.asarray(x, dtype=np.float64).reshape(-1)
    win_len = max(64, round(0.032 * sr))
    hop = max(32, round(0.010 * sr))
    lag_min = max(1, round(sr / f_max))
    lag_max = min(win_len - 1, round(sr / f_min))
    if len(x64) < win_len or lag_max <= lag_min:
        return 0.0

    rms_floor = 10.0 ** (_SILENCE_DB / 20.0)
    f0s: list[float] = []
    for start in range(0, len(x64) - win_len + 1, hop):
        frame = x64[start : start + win_len]
        frame = frame - np.mean(frame)
        if float(np.sqrt(np.mean(frame * frame))) <= rms_floor:
            continue
        corr = np.correlate(frame, frame, mode="full")[win_len - 1 :]
        if corr[0] <= _EPS:
            continue
        search = corr[lag_min : lag_max + 1]
        peak_idx = int(np.argmax(search))
        if float(search[peak_idx] / corr[0]) >= _F0_PEAK_THRESHOLD:
            f0s.append(float(sr) / float(lag_min + peak_idx))
    return float(np.median(f0s)) if f0s else 0.0


def compute_acoustic_similarity(cand_wav: Path, ref_wav: Path) -> AcousticMetrics:
    """Compute MFCC cosine similarity, MCD (dB), and candidate median F0 (Hz).

    Args:
        cand_wav: Path to the candidate synthesized WAV clip.
        ref_wav: Path to the reference speaker WAV clip.

    Returns:
        Frozen `AcousticMetrics` summary.

    Raises:
        ValueError: If candidate and reference sample rates differ.
    """
    sr_c, x_c = read_wav_mono_f32(cand_wav)
    sr_r, x_r = read_wav_mono_f32(ref_wav)
    if sr_c != sr_r:
        msg = f"Sample rate mismatch: {cand_wav} ({sr_c}) vs {ref_wav} ({sr_r})"
        raise ValueError(msg)
    mfcc_c = _extract_active_mfcc_mean(x_c, sr_c, n_mfcc=20)[1:]
    mfcc_r = _extract_active_mfcc_mean(x_r, sr_r, n_mfcc=20)[1:]
    denom = float(np.linalg.norm(mfcc_c) * np.linalg.norm(mfcc_r))
    cos_sim = float(np.dot(mfcc_c, mfcc_r) / denom) if denom > _EPS else 0.0
    mcd_db = float(
        (10.0 * math.sqrt(2.0) / math.log(10.0)) * np.linalg.norm(mfcc_c - mfcc_r)
    )
    f0_med = _estimate_f0_median_hz(x_c, sr_c)
    return AcousticMetrics(
        mfcc_cosine_sim=round(cos_sim, 4),
        mcd_db=round(mcd_db, 3),
        f0_median_hz=round(f0_med, 2),
    )


class LocalVoiceScorer:
    """Local ($0.00) ECAPA-TDNN speaker similarity and UTMOS naturalness scorer."""

    def __init__(self) -> None:
        """Verify required local ML packages and initialize lazy model handles.

        Raises:
            RuntimeError: If `speechbrain`, `torchaudio`, or `torch` is missing.
        """
        missing = [
            pkg
            for pkg in ("speechbrain", "torchaudio", "torch")
            if importlib.util.find_spec(pkg) is None
        ]
        if missing:
            msg = (
                f"Local CP-SAT tuning requires {', '.join(missing)} "
                "in the active Python environment."
            )
            raise RuntimeError(msg)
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

            hub_load = cast("Any", torch.hub.load)
            self._utmos = hub_load(
                "tarepan/SpeechMOS:v1.2.0",
                "utmos22_strong",
                trust_repo=True,
            ).eval()
        return self._utmos

    def _load_16k_tensor(self, wav_path: Path) -> Any:
        import torch
        import torchaudio

        sr, audio = read_wav_mono_f32(wav_path)
        tensor = torch.from_numpy(audio).unsqueeze(0)
        if sr != _ECAPA_SAMPLE_RATE_HZ:
            tensor = torchaudio.functional.resample(tensor, sr, _ECAPA_SAMPLE_RATE_HZ)
        return tensor

    def _get_ecapa_embedding(self, wav_path: Path) -> Any:
        import torch

        key = str(wav_path.resolve())
        if key not in self._ref_ecapa_cache:
            clf = self._get_ecapa()
            tensor = self._load_16k_tensor(wav_path)
            with torch.no_grad():
                self._ref_ecapa_cache[key] = clf.encode_batch(tensor).squeeze()
        return self._ref_ecapa_cache[key]

    def score_clip(
        self,
        wav_path: Path,
        ref_wav: Path | None,
        extra_ref_wav: Path | None = None,
    ) -> dict[str, float]:
        """Score a WAV clip with ECAPA-TDNN speaker similarity and UTMOS.

        Args:
            wav_path: Path to the candidate WAV file.
            ref_wav: Optional primary reference speaker WAV file.
            extra_ref_wav: Optional secondary reference speaker WAV file.

        Returns:
            Dictionary containing `utmos_score` and optional `ecapa_cos_sim` /
            `ecapa_extra_cos_sim` scores.
        """
        import torch

        out: dict[str, float] = {}
        tensor = self._load_16k_tensor(wav_path)

        need_primary = ref_wav is not None and ref_wav.is_file()
        need_extra = extra_ref_wav is not None and extra_ref_wav.is_file()
        if need_primary or need_extra:
            clf = self._get_ecapa()
            with torch.no_grad():
                cand_emb = clf.encode_batch(tensor).squeeze()
                if need_primary and ref_wav is not None:
                    ref_emb = self._get_ecapa_embedding(ref_wav)
                    out["ecapa_cos_sim"] = round(
                        float(
                            torch.nn.functional.cosine_similarity(
                                cand_emb, ref_emb, dim=0
                            )
                        ),
                        4,
                    )
                if need_extra and extra_ref_wav is not None:
                    extra_emb = self._get_ecapa_embedding(extra_ref_wav)
                    out["ecapa_extra_cos_sim"] = round(
                        float(
                            torch.nn.functional.cosine_similarity(
                                cand_emb, extra_emb, dim=0
                            )
                        ),
                        4,
                    )

        pred = self._get_utmos()
        with torch.no_grad():
            out["utmos_score"] = round(
                float(pred(tensor, _ECAPA_SAMPLE_RATE_HZ).item()), 4
            )
        return out
