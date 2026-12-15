from dataclasses import dataclass
from functools import partial
import jax
import jax.numpy as jnp
import scipy.signal
from .perlin import generate_fractal_noise


@dataclass
class SimulatorOptions:
    SR: float = 44100.0  # Sample rate (Hz)
    TF: float = 1.0  # Simulation duration (s)
    N: int = 32  # Number of tube sections

    u_amp: float = 400.0  # Volume velocity amplitude (cm^3/s)

    # Physical parameters in CGS units
    rho: float = 1.14e-3  # Air density (g/cm^3)
    c: float = 3.43e4  # Speed of sound (cm/s)
    mu: float = 1.86e-4  # Dynamic viscosity of air (g/(cm*s))
    Mw: float = 2.1  # Wall mass per unit area (g/cm^2)
    Bw: float = 800.0  # Wall resistance per unit area (g/(cm^2*s))
    Kw: float = 84500.0  # Wall stiffness per unit area (g/(cm^2*s^2))
    Re_crit: float = 3500.0  # Critical Reynolds number for turbulence (dimensionless)

    # FDS Parameters
    win_size: float = 0.025  # Window length (s)
    fft_size: int = 512  # FFT size for synthesis (samples)
    hop_ratio: float = 4.0  # Hop size ratio
    a_win_alpha: float = 0.25  # Tukey window shape parameter


class TransmissionLineSimulator:
    """
    Frequency Domain Vocal Simulator.

    Models acoustic propagation and turbulent noise generation using the frequency domain transmission matrix representation.
    """

    def __init__(self, opt: SimulatorOptions = SimulatorOptions()):
        self.opt = opt
        self.N = opt.N
        self.SR = opt.SR
        self.TF = opt.TF

        self.NF = int(opt.SR * opt.TF)
        self.dt = 1.0 / opt.SR

        self.lowpass = jax.vmap(self.lowpass_filter, in_axes=(0, None, None))

        self.frame_length = int(opt.SR * opt.win_size)
        self.hop_length = self.frame_length // int(opt.hop_ratio)
        self.n_windows = (self.NF - self.frame_length) // self.hop_length + 1

        n_octaves = 5
        # Resolve every octave with at least four samples per lattice cell.
        res = self.NF // (4 * 2 ** (n_octaves - 1))
        beta = 2

        self.generate_noise = partial(
            generate_fractal_noise,
            shape=self.NF,
            res=res,
            octaves=n_octaves,
            persistence=2 ** (-0.5 * beta),
            lacunarity=2,
            tileable=False,
        )
        self.generate_noise = jax.vmap(self.generate_noise)

        self.analysis_window = jnp.asarray(
            scipy.signal.windows.tukey(self.frame_length, alpha=self.opt.a_win_alpha)
        )
        self.synthesis_window = jnp.hanning(self.frame_length)

    @staticmethod
    def lowpass_response(freqs, f_c=2000.0, sr=16000.0):
        """Frequency response of the 1-pole direct-form lowpass filter."""
        alpha = 2.0 * jnp.pi * f_c / sr
        return alpha / (1.0 - (1.0 - alpha) * jnp.exp(-1j * 2.0 * jnp.pi * freqs / sr))

    @staticmethod
    def lowpass_filter(x, f_c=2000.0, sr=16000.0):
        """Direct-form lowpass filter evaluated via zero-padded FFT."""
        n = x.shape[-1]
        n_fft = 2 * n
        freqs = jnp.fft.rfftfreq(n_fft, 1.0 / sr)
        H_lp = TransmissionLineSimulator.lowpass_response(freqs, f_c=f_c, sr=sr)
        return jnp.fft.irfft(jnp.fft.rfft(x, n=n_fft) * H_lp, n=n_fft)[..., :n]

    def consonant_gate(self, u_c, noise, A, *, already_lowpassed: bool = False):
        """
        u_c: volume velocity at constriction
        noise: noise source
        A: area of constriction

        A differentiable gate for consonants
        """
        u_lp = u_c if already_lowpassed else self.lowpass(u_c, 2000.0, self.SR)
        Re2 = (
            (4.0 * self.opt.rho**2) / (jnp.pi * self.opt.mu**2) * u_lp**2 / A[..., None]
        )

        attn = jax.nn.softmax(-A, axis=0)[..., None]
        gate = jax.nn.softplus(Re2 - (self.opt.Re_crit / self.opt.u_amp) ** 2)
        u_n = 1e-4 * noise * gate * attn

        return u_n

    @partial(jax.jit, static_argnames=["self"])
    def step_frame(self, uin, A, noise, L):
        """Simulates acoustic pressure output for a single frame segment."""
        rho = self.opt.rho
        mu = self.opt.mu
        c = self.opt.c

        # Compute boundary impedance from last area
        # Eq. (2) of Birkholz & Jackel (2004)
        # -------------------------------------
        Lr = (8.0 * rho) / (3.0 * jnp.pi * jnp.sqrt(jnp.pi * A[-1]))
        Rr = (128.0 * rho * c) / (9.0 * jnp.pi**2 * A[-1])
        # -------------------------------------

        A = A[:-1]  # Remove boundary area
        circumference = jnp.sqrt(A / jnp.pi) * 2.0 * jnp.pi
        li = L / self.N
        Sa = circumference * li

        # Eq. (1) of Birkholz & Jackel (2004)
        # -------------------------------------
        Li = rho * li / (2.0 * A)
        Ri = (Sa / (2.0 * A**2)) * jnp.sqrt(rho * mu * 0.5)
        Ci = A * li / (rho * c**2)

        Lwi = self.opt.Mw / Sa
        Rwi = self.opt.Bw / Sa
        Cwi = Sa / self.opt.Kw
        # -------------------------------------

        freqs = jnp.fft.rfftfreq(len(uin), 1.0 / self.SR).clip(min=1e-8)
        omega = 2.0 * jnp.pi * freqs[None, :]
        jomega = 1j * omega

        Ri_omega = Ri[:, None] * jnp.sqrt(omega)

        Za = Ri_omega + Li[:, None] * jomega
        Zb1 = Rwi[:, None] + Lwi[:, None] * jomega + 1.0 / (jomega * Cwi[:, None])
        Zb2 = 1.0 / (jomega * Ci[:, None])
        Zb = Zb1 * Zb2 / (Zb1 + Zb2)

        jomega_f = jomega[0]
        Zr = Rr * (jomega_f * Lr) / (Rr + jomega_f * Lr)

        # Symmetric T-section transfer matrix entries: [N, F] with k11 == k00.
        k00 = 1.0 + Za / Zb
        k01 = -2.0 * Za - (Za * Za) / Zb
        k10 = -1.0 / Zb

        num_sections = k00.shape[0]

        # Explicit scalar chain (fuses in XLA registers without batched matmul launches).
        # Backward chain only needs the 2-vector r_i = [1, -Zr] @ K_bkwd[i].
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

        f00 = jnp.stack(f00s, axis=0)
        f01 = jnp.stack(f01s, axis=0)
        f10 = jnp.stack(f10s, axis=0)
        f11 = jnp.stack(f11s, axis=0)
        r0 = jnp.stack(r0s, axis=0)
        r1 = jnp.stack(r1s, axis=0)

        Z1 = -f01 / f11
        Z2 = -r1 / r0

        # Transfer functions from section n -> N, for n in 1 ... N
        H_fric = (Zr[None, :] * Z1) / (r0 * (Z1 + Z2))

        # Transfer functions from section 0 -> n, for n in 1 ... N.
        H_c = 1.0 / (f00 - f10 * Z2)

        H_tract = Zr / (f00[-1] - f10[-1] * Zr)

        uin_fft = jnp.fft.rfft(uin)

        # Inject noise (apply 2 kHz lowpass directly in frequency domain)
        H_lp = self.lowpass_response(freqs, f_c=2000.0, sr=self.SR)
        u_lp = jnp.fft.irfft(H_c * (uin_fft * H_lp)[None, ...], n=len(uin))
        u_n = self.consonant_gate(u_lp, noise, A, already_lowpassed=True)
        u_n_fft = jnp.fft.rfft(u_n)
        # ---------------------------------------------------

        pout = jnp.fft.irfft(uin_fft * H_tract + (u_n_fft * H_fric).sum(axis=0))

        return pout

    @partial(jax.jit, static_argnames=["self"])
    def rollout(self, uin, As, L, key):
        """Performs overlap-add (OLA) synthesis across frames."""

        assert As.shape[0] == self.n_windows

        frame_length = self.frame_length

        noise = self.generate_noise(key=jax.random.split(key, self.N - 1))
        noise = noise.T

        starts = self.hop_length * jnp.arange(self.n_windows)
        frame_idx = jnp.arange(frame_length)
        indices = starts[:, None] + frame_idx[None, :]

        # Window input signals
        uins = uin[indices] * self.analysis_window[None, :]
        noises = noise[indices] * self.analysis_window[None, :, None]
        noises = noises.transpose(0, 2, 1)

        # Pad to FFT size
        padding = int(self.opt.fft_size - frame_length)
        uins = jnp.pad(uins, ((0, 0), (0, padding)))
        noises = jnp.pad(noises, ((0, 0), (0, 0), (0, padding)))

        @jax.vmap
        def process_frames(uin_frame, noise_frame, A):
            pout_frame = self.step_frame(uin_frame, A, noise_frame, L)
            return pout_frame[:frame_length] * self.synthesis_window

        pout_frames = process_frames(uins, noises, As)

        # scatter-add
        pout = jnp.zeros(self.NF)
        pout = pout.at[indices].add(pout_frames)

        return pout
