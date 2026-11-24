#!/usr/bin/env python3
"""Render a seamless-loop "living background" video from a still image.

Slow push-in + drift + subtle rotation, floating dust, warm bokeh orbs,
pulsing light leak, vignette and film grain.  Every motion is a periodic
function of the loop duration, so frame 0 == frame N (perfect loop).
Audio is muxed from a WAV file.
"""
import argparse
import math

import av
import cv2
import numpy as np


# ----------------------------------------------------------------- sprites
def make_bokeh_sprite(size, color=(1.0, 0.86, 0.68), softness=1.0):
    r = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - r + 0.5) ** 2 + (yy - r + 0.5) ** 2) / r
    a = np.clip(1.0 - d, 0.0, 1.0) ** (2.0 * softness)
    spr = np.empty((size, size, 3), np.float32)
    for c in range(3):
        spr[..., c] = a * color[c]
    return spr


def make_dust_sprite(size=17):
    r = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - r + 0.5) ** 2 + (yy - r + 0.5) ** 2) / r
    a = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
    return np.repeat(a[..., None], 3, axis=2).astype(np.float32)


def add_sprite(img, sprite, x, y, alpha):
    h, w = sprite.shape[:2]
    x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sub = sprite[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    img[dy0:dy1, dx0:dx1] += sub * alpha


# ----------------------------------------------------------------- render
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default='background/office_hero_golden.jpg')
    ap.add_argument('--audio', default='audio/office_ambience.wav')
    ap.add_argument('--out', default='background/office_ambient_1080p.mp4')
    ap.add_argument('--duration', type=float, default=180.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--crf', type=int, default=20)
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--zoom', type=float, default=0.055)
    ap.add_argument('--drift', type=float, default=22.0)
    ap.add_argument('--rotate', type=float, default=0.14)
    ap.add_argument('--preview', type=float, default=0.0,
                    help='render only this many seconds (testing)')
    ap.add_argument('--silent', action='store_true')
    args = ap.parse_args()

    W, H = args.width, args.height
    T = args.duration
    nframes = int(round((args.preview or T) * args.fps))

    base = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if base is None:
        raise SystemExit(f'cannot read {args.image}')
    bh, bw = base.shape[:2]
    # overscan so the camera can drift/zoom without exposing borders
    OW, OH = int(W * 1.10), int(H * 1.10)
    base = cv2.resize(base, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(base, (0, 0), 1.2)
    base = cv2.addWeighted(base, 0.72, blur, 0.28, 0)

    # --- static masks
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W * 0.16) / (W * 0.80)) ** 2 +
                ((yy - H * 0.02) / (H * 0.85)) ** 2)
    leak = (np.clip(1.0 - d, 0.0, 1.0) ** 2.4)[..., None]
    leak_color = np.array([1.0, 0.80, 0.58], np.float32)

    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    vig = np.clip(1.0 - 0.26 * (dx ** 2 + dy ** 2) ** 1.15, 0.0, 1.0)
    vig = vig[..., None].astype(np.float32)

    # --- particles
    rng = np.random.default_rng(2026)
    dust_sprite = make_dust_sprite(17)
    dust = []
    for _ in range(220):
        dust.append((rng.uniform(0, W), rng.uniform(0, H),
                     rng.uniform(18, 70), rng.uniform(12, 50),
                     rng.uniform(0, 2 * math.pi),
                     rng.uniform(0.35, 1.0),
                     rng.uniform(0.15, 0.70)))

    bokeh = []
    for i in range(22):
        size = int(rng.integers(90, 340))
        spr = make_bokeh_sprite(size, color=(1.0, rng.uniform(0.80, 0.93),
                                             rng.uniform(0.62, 0.80)),
                                softness=rng.uniform(0.8, 1.6))
        bokeh.append((spr, rng.uniform(0, W), rng.uniform(0, H),
                      rng.uniform(40, 150), rng.uniform(30, 110),
                      rng.uniform(0, 2 * math.pi),
                      rng.uniform(0.030, 0.085)))

    # --- output
    container = av.open(args.out, 'w', format='mp4')
    vs = container.add_stream('libx264', rate=args.fps)
    vs.width, vs.height = W, H
    vs.pix_fmt = 'yuv420p'
    vs.options = {'crf': str(args.crf), 'preset': args.preset,
                  'movflags': '+faststart', 'profile': 'high',
                  'level': '4.1', 'g': str(args.fps * 2)}

    audio_src = None
    astream = None
    audio_iter = None
    audio_samples = 0
    if not args.silent:
        audio_src = av.open(args.audio)
        ast = audio_src.streams.audio[0]
        astream = container.add_stream('aac', rate=ast.codec_context.sample_rate)
        astream.layout = 'stereo'
        astream.bit_rate = 192000
        audio_iter = audio_src.decode(audio=0)

    grain = np.empty((H, W, 1), np.float32)
    ph0 = 2 * math.pi / T

    for i in range(nframes):
        t = i / args.fps
        ph = ph0 * t

        # camera: slow push-in, drift, tiny rotation (all period == T)
        z = 1.0 + args.zoom * (1.0 - math.cos(ph)) / 2.0
        cx = OW / 2.0 + args.drift * math.sin(ph)
        cy = OH / 2.0 + args.drift * 0.65 * math.sin(ph + math.pi / 2)
        ang = args.rotate * math.sin(ph + 0.7)
        sc = W / (OW / z)
        M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
        M[0, 2] += W / 2.0 - cx
        M[1, 2] += H / 2.0 - cy

        frame = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        f = frame.astype(np.float32)

        # light leak breathing
        la = 0.10 + 0.05 * math.sin(ph * 2 + 1.0)
        f += leak * (leak_color * la)

        # bokeh orbs
        for spr, bx, by, ax, ay, phase, alpha in bokeh:
            x = bx + ax * math.sin(ph + phase)
            y = by + ay * math.sin(ph + phase + 1.3)
            a = alpha * (0.65 + 0.35 * math.sin(ph * 3 + phase))
            add_sprite(f, spr, x, y, a)

        # dust motes
        for bx, by, ax, ay, phase, size, alpha in dust:
            x = bx + ax * math.sin(ph + phase)
            y = by + ay * math.sin(ph + phase + 1.9)
            tw = 0.55 + 0.45 * math.sin(ph * 4 + phase * 2)
            add_sprite(f, dust_sprite, x, y, alpha * tw)

        f *= vig

        cv2.randn(grain, 0.0, 2.6)
        f += grain

        out = np.clip(f, 0, 255).astype(np.uint8)
        vf = av.VideoFrame.from_ndarray(out, format='bgr24')
        for pkt in vs.encode(vf):
            container.mux(pkt)

        if astream is not None:
            target = int(round((i + 1) * astream.codec_context.sample_rate / args.fps))
            while audio_samples < target:
                af = next(audio_iter, None)
                if af is None:
                    break
                audio_samples += af.samples
                for pkt in astream.encode(af):
                    container.mux(pkt)

        if i % 300 == 0:
            print(f'  frame {i}/{nframes}  ({i / args.fps:.0f}s)', flush=True)

    for pkt in vs.encode(None):
        container.mux(pkt)
    if astream is not None:
        for pkt in astream.encode(None):
            container.mux(pkt)
    container.close()
    if audio_src is not None:
        audio_src.close()
    print(f'done: {args.out}  {nframes} frames  {nframes / args.fps:.1f}s')


if __name__ == '__main__':
    main()
