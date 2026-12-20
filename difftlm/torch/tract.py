"""PyTorch transmission-line simulators.

``step_frame`` simulates a single frame. ``rollout`` uses overlap-add.
Areas have shape ``(N + 1,)`` per frame, in cm^2. This differs
from the area convention and options used by the JAX simulator in ``difftlm.jax.tract``.
"""

from dataclasses import dataclass
import math

import scipy.signal
import torch
import torch.nn.functional as F

from .perlin import generate_fractal_noise_1d


@dataclass
class TransmissionOptions:
    SR: float = 44100.0  # Sample rate (Hz)
    TF: float = 1.0  # Simulation duration (s)
    N: int = 20  # Number of spatial intervals; supply N + 1 areas
    fft_size: float = 0.025  # Analysis frame duration (s)

    u_amp: float = 400.0  # Volume velocity amplitude (cm^3/s)

    # Physical parameters in CGS units
    rho: float = 1.14e-3  # Density of air (g/cm^3)
    c: float = 3.43e4  # Speed of sound (cm/s)
    mu: float = 1.86e-4  # Dynamic viscosity of air (g/(cm*s))
    Mw: float = 2.1  # Wall mass (g/cm^2)
    Bw: float = 800.0  # Wall resistance (g/(cm^2*s))
    Kw: float = 84500.0  # Wall stiffness (g/(cm^2*s^2))
    Re_crit: float = 3500.0  # Critical Reynolds number for turbulence (dimensionless)


class TransmissionLineSimulatorVowel:
    """Vowel-only transmission-line model with differentiable tube areas."""

    _hop_ratio = 4
    _window_input = False

    def __init__(self, opt: TransmissionOptions | None = None):
        self.opt = opt if opt is not None else TransmissionOptions()
        self.N = self.opt.N

        self.calc_derived_parameters()
        self.a_window = torch.from_numpy(
            scipy.signal.windows.tukey(self.frame_length, alpha=0.25)
        )

    def calc_derived_parameters(self):
        self.SR = self.opt.SR
        self.TF = self.opt.TF

        self.NF = int(self.SR * self.TF)
        self.dt = 1 / self.SR

        self.frame_length = int(self.SR * self.opt.fft_size)
        self.hop_length = self.frame_length // self._hop_ratio

        if self.N < 1 or self.hop_length < 1:
            raise ValueError(
                "N must be positive and the frame must span at least one hop"
            )
        self.n_windows = max(0, (self.NF - self.frame_length) // self.hop_length + 1)

    @staticmethod
    def detect_constriction(Ai, threshold=0.2):
        return Ai < threshold

    def _transfer_elements(self, uin, Ai, L):
        """Build symmetric T-section entries (k00==k11, k01, k10) in [N+1, ..., F] and lip impedance."""
        if (
            uin.ndim not in (1, 2)
            or uin.shape[-1] == 0
            or Ai.shape != (*uin.shape[:-1], self.N + 1)
        ):
            raise ValueError(
                "expected a nonempty 1-D or 2-D input and matching (..., N + 1) areas"
            )

        Ai_t = Ai.transpose(0, 1) if Ai.ndim == 2 else Ai

        rho = self.opt.rho
        mu = self.opt.mu
        c = self.opt.c

        circumference = torch.sqrt(Ai_t / math.pi) * 2 * math.pi
        li = L / self.N
        Sa = circumference * li  # Wall surface area of each section

        # Tube and wall elements, Eq. (1) of Birkholz & Jackel (2004)
        # -------------------------------------
        Li = rho * li / (2 * Ai_t)
        Ri = (Sa / (2 * Ai_t**2)) * (rho * mu * 0.5) ** 0.5
        Ci = Ai_t * li / (rho * c**2)

        Lwi = self.opt.Mw / Sa
        Rwi = self.opt.Bw / Sa
        Cwi = Sa / self.opt.Kw
        # -------------------------------------

        # Lip radiation, Eq. (2) of Birkholz & Jackel (2004)
        Lr = (8 * rho) / (3 * math.pi * torch.sqrt(math.pi * Ai_t[-1]))
        Rr = (128 * rho * c) / (9 * math.pi**2 * Ai_t[-1])

        freqs = torch.fft.rfftfreq(
            uin.shape[-1],
            1 / self.SR,
            device=uin.device,
            dtype=Ai.dtype,
        ).clamp(min=1e-8)
        omega = 2 * math.pi * freqs
        jomega = 1j * omega

        Ri_omega = Ri[..., None] * torch.sqrt(omega)
        Za = Ri_omega + Li[..., None] * jomega
        Zb1 = Rwi[..., None] + Lwi[..., None] * jomega + 1 / (jomega * Cwi[..., None])
        Zb2 = 1 / (jomega * Ci[..., None])
        Zb = Zb1 * Zb2 / (Zb1 + Zb2)

        Lr_f = Lr[..., None]
        Rr_f = Rr[..., None]
        Zr = Rr_f * (jomega * Lr_f) / (Rr_f + jomega * Lr_f)

        k00 = 1 + Za / Zb
        k01 = -2 * Za - (Za * Za) / Zb
        k10 = -1 / Zb

        return k00, k01, k10, Zr

    def _transfer_matrices(self, uin, Ai, L):
        """Build the transfer matrix for each tube section and the lip impedance."""
        k00, k01, k10, Zr = self._transfer_elements(uin, Ai, L)
        Ks = torch.stack([k00, k01, k10, k00], dim=-1).transpose(0, -2)
        Ks = Ks.reshape(*Ks.shape[:-1], 2, 2)
        return Ks, Zr

    def step_frame(self, uin, Ai, L=15):
        """Return one pressure frame (or batch of frames), matching the shape of ``uin``."""
        k00, k01, k10, Zr = self._transfer_elements(uin, Ai, L)

        # Collapse K = K_N @ ... @ K_0 into the 2-vector r = [1, -Zr] @ K.
        r0 = k00[-1] - Zr * k10[-1]
        r1 = k01[-1] - Zr * k00[-1]
        for i in range(self.N - 1, -1, -1):
            ka, kb, kc = k00[i], k01[i], k10[i]
            r0, r1 = r0 * ka + r1 * kc, r0 * kb + r1 * ka

        H_tract = Zr / r0
        uin_fft = torch.fft.rfft(uin, dim=-1)
        pout = torch.fft.irfft(uin_fft * H_tract, n=uin.shape[-1], dim=-1)

        return pout

    def rollout(self, uin, Ais, *args, **kwargs):
        """Overlap-add one pressure frame per row of Ais (frames, N + 1).

        Extra arguments go directly to step_frame (``L``, and for the fricative
        model a keyword-only ``generator`` for reproducible noise shared across frames).
        """
        if uin.ndim != 1 or Ais.ndim != 2 or Ais.shape[1] != self.N + 1:
            raise ValueError("expected input (samples,) and areas (frames, N + 1)")

        frame_length = self.frame_length
        hop_length = self.hop_length
        num_frames = len(Ais)

        if num_frames < 1:
            raise ValueError("at least one area frame is required")

        out_len = hop_length * (num_frames - 1) + frame_length
        if out_len > len(uin):
            raise ValueError("input is too short for the supplied area frames")

        # The fricative model applies a Tukey window before padding for the FFT.
        uins = uin.unfold(0, frame_length, hop_length)[:num_frames]
        if self._window_input:
            analysis_window = self.a_window.to(device=uin.device, dtype=uin.dtype)
            uins = uins * analysis_window

            fft_size = 1 << (frame_length - 1).bit_length()
            uins = F.pad(uins, (0, fft_size - frame_length))

        pout_frames = self.step_frame(uins, Ais, *args, **kwargs)

        synthesis_window = torch.hann_window(
            frame_length, device=pout_frames.device, dtype=Ais.dtype
        )
        pout_frames = pout_frames[:, :frame_length] * synthesis_window

        starts = torch.arange(num_frames, device=pout_frames.device) * hop_length
        indices = (
            starts[:, None]
            + torch.arange(frame_length, device=pout_frames.device)[None, :]
        )
        pout = pout_frames.new_zeros(out_len).scatter_add(
            0, indices.reshape(-1), pout_frames.reshape(-1)
        )

        return pout


class TransmissionLineSimulator(TransmissionLineSimulatorVowel):
    """Transmission-line model with differentiable turbulence injection."""

    _hop_ratio = 8
    _window_input = True

    @staticmethod
    def lowpass_response(freqs, f_c=2000.0, sr=16000.0):
        """Frequency response of the 1-pole direct-form lowpass filter."""
        alpha = 2.0 * math.pi * f_c / sr
        return alpha / (
            1.0 - (1.0 - alpha) * torch.exp(-1j * 2.0 * math.pi * freqs / sr)
        )

    @staticmethod
    def lowpass_filter(x, f_c=2000.0, sr=16000.0):
        """Direct-form lowpass filter evaluated via zero-padded FFT."""
        n = x.shape[-1]
        n_fft = 2 * n
        freqs = torch.fft.rfftfreq(n_fft, 1.0 / sr, device=x.device, dtype=x.dtype)
        H_lp = TransmissionLineSimulator.lowpass_response(freqs, f_c=f_c, sr=sr)
        return torch.fft.irfft(
            torch.fft.rfft(x, n=n_fft, dim=-1) * H_lp, n=n_fft, dim=-1
        )[..., :n]

    def consonant_gate(self, u_c, noise, Ai, *, already_lowpassed: bool = False):
        """Gate turbulence using the lowpass-filtered volume velocity and area at each constriction."""
        u_lp = (
            u_c
            if already_lowpassed
            else self.lowpass_filter(u_c, f_c=2000.0, sr=self.SR)
        )
        rho = self.opt.rho
        mu = self.opt.mu
        Re2 = 4 * rho**2 / (math.pi * mu**2) * u_lp**2 / Ai[..., None]

        attn = torch.softmax(-Ai, dim=0)[..., None]
        gate = F.softplus(Re2 - (self.opt.Re_crit / self.opt.u_amp) ** 2)
        return 0.001 * noise * attn * gate

    def step_frame(self, uin, Ai, L=15, *, generator=None):
        """Simulate the pressure from glottal flow and turbulence for one frame or a batch."""
        k00, k01, k10, Zr = self._transfer_elements(uin, Ai, L)
        num_sections = k00.shape[0]

        # Explicit scalar chain + 2-vector backward r_i = [1, -Zr] @ K_bkwd[i].
        f00s, f01s, f10s, f11s = [k00[0]], [k01[0]], [k10[0]], [k00[0]]
        r0s = [k00[-1] - Zr * k10[-1]]
        r1s = [k01[-1] - Zr * k00[-1]]

        for i in range(1, num_sections):
            ka, kb, kc = k00[i], k01[i], k10[i]
            p00, p01, p10, p11 = f00s[-1], f01s[-1], f10s[-1], f11s[-1]
            f00s.append(ka * p00 + kb * p10)
            f01s.append(ka * p01 + kb * p11)
            f10s.append(kc * p00 + ka * p10)
            f11s.append(kc * p01 + ka * p11)

            j = num_sections - 1 - i
            ja, jb, jc = k00[j], k01[j], k10[j]
            pr0, pr1 = r0s[-1], r1s[-1]
            r0s.append(pr0 * ja + pr1 * jc)
            r1s.append(pr0 * jb + pr1 * ja)

        f00 = torch.stack(f00s, dim=0)
        f01 = torch.stack(f01s, dim=0)
        f10 = torch.stack(f10s, dim=0)
        f11 = torch.stack(f11s, dim=0)
        r0 = torch.stack(r0s, dim=0)
        r1 = torch.stack(r1s, dim=0)

        Z1 = -f01 / f11
        Z2 = -r1 / r0

        # Transfer functions from each section to the lips
        H_fric = (Zr[None, ...] * Z1) / (r0 * (Z1 + Z2))

        # Transfer functions from the glottis to each section
        H_c = 1 / (f00 - f10 * Z2)
        H_tract = Zr / (f00[-1] - f10[-1] * Zr)

        n_samples = uin.shape[-1]
        freqs = torch.fft.rfftfreq(
            n_samples, 1 / self.SR, device=uin.device, dtype=Ai.dtype
        )
        H_lp = self.lowpass_response(freqs, f_c=2000.0, sr=self.SR)
        uin_fft = torch.fft.rfft(uin, dim=-1)

        # Volume velocity at each constriction (apply 2 kHz lowpass directly in frequency domain)
        u_lp = torch.fft.irfft(H_c * (uin_fft * H_lp)[None, ...], n=n_samples, dim=-1)

        # Inject turbulence at the constrictions.
        n_octaves = 5
        res = max(1, self.frame_length // 8)
        noise_length = max(n_samples, res * 2 ** (n_octaves - 1))
        noise = generate_fractal_noise_1d(
            noise_length,
            res,
            octaves=n_octaves,
            persistence=0.5,
            device=uin.device,
            dtype=uin.dtype,
            generator=generator,
        )[:n_samples]

        Ai_t = Ai.transpose(0, 1) if Ai.ndim == 2 else Ai
        u_n = self.consonant_gate(u_lp, noise, Ai_t, already_lowpassed=True)
        u_n_fft = torch.fft.rfft(u_n, dim=-1)

        pout_fft = uin_fft * H_tract + (u_n_fft * H_fric).sum(dim=0)
        pout = torch.fft.irfft(pout_fft, n=n_samples, dim=-1)

        return pout
