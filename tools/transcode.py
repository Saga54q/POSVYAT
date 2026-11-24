#!/usr/bin/env python3
"""Re-encode the rendered background to a git-friendly bitrate.

The grain in the master costs a lot of bits, so a light blur is applied
before encoding (invisible on a projected backdrop).  Audio is re-encoded
to 160 kbps AAC and interleaved with the video.
"""
import argparse
import av
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--crf', type=int, default=25)
ap.add_argument('--preset', default='medium')
ap.add_argument('--blur', type=float, default=0.7)
ap.add_argument('--scale', type=float, default=1.0)
args = ap.parse_args()

inp = av.open(args.src)
out = av.open(args.dst, 'w', format='mp4')

vs = inp.streams.video[0]
fps = vs.average_rate
ost = out.add_stream('libx264', rate=fps)
ost.height = int(vs.codec_context.height * args.scale) // 2 * 2
ost.width = int(vs.codec_context.width * args.scale) // 2 * 2
ost.pix_fmt = 'yuv420p'
ost.options = {'crf': str(args.crf), 'preset': args.preset,
               'movflags': '+faststart', 'profile': 'high', 'level': '4.1'}

ast = inp.streams.audio[0]
sr = ast.codec_context.sample_rate
oast = out.add_stream('aac', rate=sr)
oast.layout = 'stereo'
oast.bit_rate = 160000

audio_iter = iter(inp.decode(ast))
audio_samples = 0

for i, frame in enumerate(inp.decode(vs)):
    img = frame.to_ndarray(format='bgr24')
    if args.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), args.blur)
    if args.scale != 1.0:
        img = cv2.resize(img, (ost.width, ost.height), interpolation=cv2.INTER_AREA)
    vf = av.VideoFrame.from_ndarray(img, format='bgr24')
    for pkt in ost.encode(vf):
        out.mux(pkt)

    target = int(round((i + 1) * sr / fps))
    while audio_samples < target:
        af = next(audio_iter, None)
        if af is None:
            break
        audio_samples += af.samples
        for pkt in oast.encode(af):
            out.mux(pkt)

for pkt in ost.encode(None):
    out.mux(pkt)
for pkt in oast.encode(None):
    out.mux(pkt)
out.close()
inp.close()
print('done', args.dst)
