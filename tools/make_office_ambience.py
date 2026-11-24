#!/usr/bin/env python3
"""Procedural office ambience generator.

Builds a seamless-loop stereo soundscape: HVAC hum, distant chatter,
keyboards, mouse clicks, phone rings, printer, footsteps, doors.
Output: WAV 48 kHz stereo.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR = 180.0          # final loop length, seconds
FADE = 4.0           # crossfade used to make the loop seamless
N = int(SR * (DUR + FADE))


# ---------------------------------------------------------------- helpers
def bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], btype='band')
    return signal.lfilter(b, a, x)


def lp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), btype='low')
    return signal.lfilter(b, a, x)


def hp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), btype='high')
    return signal.lfilter(b, a, x)


def norm(x, peak=1.0):
    m = np.max(np.abs(x)) + 1e-12
    return x / m * peak


def place(buf, sig, t0, pan=0.0, gain=1.0):
    """Add mono `sig` into stereo `buf` at time t0 with constant-power pan."""
    i0 = int(t0 * SR)
    if i0 >= buf.shape[1] or i0 < 0:
        return
    n = min(len(sig), buf.shape[1] - i0)
    if n <= 0:
        return
    th = (pan + 1.0) * np.pi / 4.0
    buf[0, i0:i0 + n] += sig[:n] * gain * np.cos(th)
    buf[1, i0:i0 + n] += sig[:n] * gain * np.sin(th)


def env_ad(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-6), 1.0) * np.exp(-t / max(decay, 1e-6))


# ---------------------------------------------------------------- layers
def room_tone(seed=11):
    """HVAC + broadband room noise, very low and constant."""
    r = np.random.default_rng(seed)
    t = np.arange(N) / SR
    pink = r.standard_normal(N)
    # 1/f shaping in the frequency domain
    spec = np.fft.rfft(pink)
    freqs = np.fft.rfftfreq(N, 1 / SR)
    spec /= np.sqrt(np.maximum(freqs, 20.0) / 20.0)
    pink = np.fft.irfft(spec, N)
    pink = lp(pink, 600)
    hum = 0.35 * np.sin(2 * np.pi * 50 * t) + 0.12 * np.sin(2 * np.pi * 100 * t)
    lfo = 0.85 + 0.15 * np.sin(2 * np.pi * 0.037 * t)
    mono = norm(pink) * lfo + hum * 0.02
    buf = np.zeros((2, N))
    buf[0] = mono
    buf[1] = np.roll(mono, 311)
    return buf * 0.5


def air(seed=12):
    r = np.random.default_rng(seed)
    t = np.arange(N) / SR
    n = r.standard_normal(N)
    n = bp(n, 180, 900)
    n = norm(n)
    lfo = 0.55 + 0.45 * np.sin(2 * np.pi * 0.021 * t + 1.2)
    buf = np.zeros((2, N))
    buf[0] = n * lfo
    buf[1] = np.roll(n, 977) * (0.55 + 0.45 * np.sin(2 * np.pi * 0.017 * t))
    return buf * 0.35


def chatter(seed=21):
    """Distant unintelligible conversation: speech-shaped noise bursts."""
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    t = r.uniform(0, 3.0)
    while t < DUR + FADE:
        phrase = r.uniform(0.5, 3.2)
        tt = t
        while tt < t + phrase:
            syl = r.uniform(0.06, 0.20)
            gap = r.uniform(0.015, 0.09)
            n = int(syl * SR)
            src = bp(r.standard_normal(n),
                     r.uniform(260, 480), r.uniform(1100, 2400))
            src = norm(src)
            e = env_ad(n, 0.012, syl * 0.7)
            place(buf, src * e * r.uniform(0.4, 1.0), tt,
                  r.uniform(-0.75, 0.75), 1.0)
            tt += syl + gap
        t += phrase + r.uniform(0.35, 1.8)
    return buf * 0.22


def _click(r):
    n = int(r.uniform(0.0025, 0.007) * SR)
    s = bp(r.standard_normal(n), 1800, 7500)
    s *= np.exp(-np.arange(n) / (n * 0.30))
    return norm(s) * r.uniform(0.3, 1.0)


def typist(seed, pan, gain=1.0):
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    t = r.uniform(0, 4.0)
    while t < DUR + FADE:
        for _ in range(int(r.integers(3, 14))):
            place(buf, _click(r), t + r.uniform(0, 0.003),
                  pan + r.uniform(-0.05, 0.05), gain * r.uniform(0.5, 1.0))
            t += r.uniform(0.05, 0.16)
        if r.random() < 0.35:                      # space bar thump
            n = int(0.02 * SR)
            s = lp(r.standard_normal(n), 420)
            s *= np.exp(-np.arange(n) / (n * 0.35))
            place(buf, norm(s), t, pan, gain * 0.7)
            t += 0.06
        t += r.uniform(2.0, 11.0)
    return buf


def phone(seed=31):
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    for _ in range(int(r.integers(1, 3))):
        t0 = r.uniform(18.0, DUR - 25.0)
        pan = r.uniform(-0.6, 0.6)
        for rep in range(int(r.integers(1, 3))):
            t = t0 + rep * 4.2
            n = int(1.1 * SR)
            tt = np.arange(n) / SR
            s = (np.sin(2 * np.pi * 440 * tt) + np.sin(2 * np.pi * 480 * tt)) / 2
            s *= 0.55 + 0.45 * np.sin(2 * np.pi * 20 * tt)   # ring warble
            s *= np.minimum(tt / 0.02, 1.0)
            s = lp(s, 2600)
            place(buf, norm(s), t, pan, 0.9)
    return buf * 0.045


def printer(seed=41):
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    for _ in range(int(r.integers(1, 3))):
        t0 = r.uniform(12.0, DUR - 25.0)
        n = int(r.uniform(1.6, 3.0) * SR)
        tt = np.arange(n) / SR
        s = bp(r.standard_normal(n), 450, 3600)
        s = norm(s) * (0.65 + 0.35 * np.sin(2 * np.pi * 13 * tt))
        s *= np.minimum(tt / 0.12, 1.0) * np.minimum((n / SR - tt) / 0.25, 1.0)
        place(buf, s, t0, r.uniform(-0.5, 0.5), 0.55)
    return buf * 0.05


def footsteps(seed=51):
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    for _ in range(int(r.integers(3, 6))):
        t0 = r.uniform(6.0, DUR - 20.0)
        pan = r.uniform(-0.65, 0.65)
        for i in range(int(r.integers(3, 7))):
            n = int(0.12 * SR)
            s = lp(r.standard_normal(n), r.uniform(180, 380))
            s *= np.exp(-np.arange(n) / (n * 0.22))
            place(buf, norm(s), t0 + i * r.uniform(0.45, 0.62),
                  pan, r.uniform(0.5, 1.0))
    return buf * 0.018


def door(seed=61):
    r = np.random.default_rng(seed)
    buf = np.zeros((2, N))
    for _ in range(2):
        t0 = r.uniform(10.0, DUR - 20.0)
        pan = r.uniform(-0.7, 0.7)
        n = int(0.18 * SR)                            # thud
        s = lp(r.standard_normal(n), 220)
        s *= np.exp(-np.arange(n) / (n * 0.3))
        place(buf, norm(s), t0, pan, 0.8)
        n = int(0.35 * SR)                            # swish
        s = bp(r.standard_normal(n), 900, 3800)
        s *= np.hanning(n)
        place(buf, norm(s), t0 + 0.05, pan, 0.5)
    return buf * 0.02


def make_ir(seed=71, dur=0.9):
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    ir = r.standard_normal((2, n)) * np.exp(-t / 0.30)
    atk = int(0.008 * SR)
    ir[:, :atk] *= np.linspace(0, 1, atk)
    ir[0] = lp(ir[0], 6500)
    ir[1] = lp(ir[1], 6500)
    ir /= np.sqrt((ir ** 2).sum(axis=1, keepdims=True))
    return ir


def reverb(x, ir):
    out = np.zeros_like(x)
    for ch in range(2):
        out[ch] = signal.fftconvolve(x[ch], ir[ch])[:x.shape[1]]
    return out


# ---------------------------------------------------------------- build
def compress(x, thresh_db=-24.0, ratio=2.5, tau=0.06):
    """Gentle broadband compressor so the bed sits closer to the events."""
    env = np.abs(x).max(axis=0)
    a = np.exp(-1.0 / (tau * SR))
    env = signal.lfilter([1 - a], [1, -a], env)
    thr = 10 ** (thresh_db / 20.0)
    g = np.ones_like(env)
    m = env > thr
    g[m] = (env[m] / thr) ** (1.0 / ratio - 1.0)
    g = signal.lfilter([1 - a], [1, -a], g)
    return x * g


def build():
    room = room_tone() * 0.25
    amb = air() * 0.30

    dry = np.zeros((2, N))
    dry += chatter() * 0.9
    dry += typist(101, -0.55, 1.0) * 1.6
    dry += typist(102, 0.35, 0.85) * 1.5
    dry += typist(103, 0.7, 0.6) * 1.4
    dry += phone() * 4.0
    dry += printer() * 15.0
    dry += footsteps() * 18.0
    dry += door() * 30.0

    wet = reverb(dry, make_ir())

    mix = room * 1.0 + amb * 1.0 + dry * 1.0 + wet * 0.35
    mix = hp(mix, 35)
    mix = compress(mix)
    mix = np.tanh(mix * 1.6) * 0.9

    # seamless loop: crossfade the tail into the head
    nf = int(FADE * SR)
    ramp = np.linspace(0, 1, nf)
    ramp = np.sin(ramp * np.pi / 2) ** 2
    head = mix[:, :nf].copy()
    tail = mix[:, N - nf:N].copy()
    mix = mix[:, :int(DUR * SR)].copy()
    mix[:, :nf] = head * np.sqrt(1 - ramp) + tail * np.sqrt(ramp)

    mix = norm(mix, 0.72)
    return mix


if __name__ == '__main__':
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else 'office_ambience.wav'
    audio = build()
    wavfile.write(out, SR, (audio.T * 32767).astype(np.int16))
    rms = np.sqrt((audio ** 2).mean())
    print(f'wrote {out}: {audio.shape[1]/SR:.1f}s  peak={np.abs(audio).max():.3f}  rms={rms:.4f}')
