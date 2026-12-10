#!/usr/bin/env python3
"""Live wake word test on the Pi: mic -> features -> oi_sera.onnx -> score.

    python scripts/pi_live.py                      # listen on the mic
    python scripts/pi_live.py --wav take.wav       # score a file instead
    python scripts/pi_live.py --wav a.wav b.wav    # score several files

Prints a score roughly 12 times a second. Above --threshold (smoothed over 5
scores, like the real detector) it prints WAKE WORD.

Needs only onnxruntime + numpy. The two feature models are downloaded on first
run from the openWakeWord release.
"""

import argparse
import collections
import os
import subprocess
import sys
import time
import wave

import numpy as np
import onnxruntime as ort

SR = 16000
WINDOW = 20480      # 1.28 s of audio per mel pass (live)
CLIP = 32000        # 2 s, what the model was trained on (file mode)
MEL_FRAMES = 76     # what the embedding model eats
FRAMES = 16         # embeddings the head expects (2 s of speech)
HOP = 1280          # 80 ms per step

MODEL_URLS = {
    'melspectrogram.onnx': 'https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx',
    'embedding_model.onnx': 'https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx',
}


def ensure_models(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            print('downloading', name, flush=True)
            subprocess.run(['curl', '-sL', '-o', path, url], check=True)


class Featurizer:
    """Audio -> one 96-number embedding. Same math as openWakeWord's offline path."""

    def __init__(self, model_dir: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.mel = ort.InferenceSession(os.path.join(model_dir, 'melspectrogram.onnx'),
                                        sess_options=opts, providers=['CPUExecutionProvider'])
        self.emb = ort.InferenceSession(os.path.join(model_dir, 'embedding_model.onnx'),
                                        sess_options=opts, providers=['CPUExecutionProvider'])

    def embedding(self, audio: np.ndarray) -> np.ndarray:
        spec = np.squeeze(self.mel.run(None, {'input': audio.astype(np.float32)[None]})[0])
        spec = spec / 10.0 + 2.0                      # openWakeWord's fixed transform
        if spec.shape[0] < MEL_FRAMES:
            spec = np.pad(spec, ((MEL_FRAMES - spec.shape[0], 0), (0, 0)))
        window = spec[-MEL_FRAMES:][None, :, :, None]   # most recent 0.76 s, (1, 76, 32, 1)
        return self.emb.run(None, {'input_1': window})[0].reshape(-1)

    def embeddings(self, audio: np.ndarray) -> np.ndarray:
        """All embeddings for a clip, stride 8 frames — the training path exactly."""
        spec = np.squeeze(self.mel.run(None, {'input': audio.astype(np.float32)[None]})[0])
        spec = spec / 10.0 + 2.0
        if spec.shape[0] < MEL_FRAMES:
            spec = np.pad(spec, ((MEL_FRAMES - spec.shape[0], 0), (0, 0)))
        batch = np.stack([spec[i:i+MEL_FRAMES] for i in range(0, spec.shape[0]-MEL_FRAMES+1, 8)])
        out = self.emb.run(None, {'input_1': batch[..., None]})[0]
        return out.reshape(len(batch), -1)


class Detector:
    def __init__(self, model_path: str, model_dir: str, threshold: float, smooth_k: int = 5):
        self.feat = Featurizer(model_dir)
        self.head = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.threshold = threshold
        self.smooth_k = smooth_k
        self.recent = collections.deque(maxlen=FRAMES)
        self.scores = collections.deque(maxlen=smooth_k)

    def push(self, audio: np.ndarray) -> tuple[float, float]:
        """Feed 1.28 s of int16 audio. Returns (raw score, smoothed score)."""
        self.recent.append(self.feat.embedding(audio))
        if len(self.recent) < FRAMES:
            return 0.0, 0.0
        x = np.stack(self.recent)[None].astype(np.float32)
        raw = float(self.head.run(None, {'input': x})[0].reshape(-1)[0])
        self.scores.append(raw)
        return raw, float(sum(self.scores) / len(self.scores))


def read_wav(path: str) -> np.ndarray:
    with wave.open(path) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(1).astype(np.int16)
        if w.getframerate() != SR:
            raise SystemExit(f'{path}: expected {SR} Hz, got {w.getframerate()}')
    return data


def run_wavs(det: Detector, paths: list[str]) -> None:
    """Score a file the way it was trained: 2 s of audio -> 16 embeddings -> one score."""
    for path in paths:
        audio = read_wav(path)
        if len(audio) < CLIP:
            audio = np.pad(audio, (0, CLIP - len(audio)))
        recent = collections.deque(maxlen=det.smooth_k)
        best = 0.0
        for start in range(0, len(audio) - CLIP + 1, 1600):
            feats = det.feat.embeddings(audio[start:start+CLIP])[-FRAMES:]
            if len(feats) < FRAMES:
                continue
            raw = float(det.head.run(None, {'input': feats[None].astype(np.float32)})[0].reshape(-1)[0])
            recent.append(raw)
            best = max(best, sum(recent) / len(recent))
        hit = 'WAKE WORD' if best > det.threshold else '-'
        print(f'{os.path.basename(path):40s} best smoothed score {best:.3f}  {hit}')


def mic_chunks(device: str, chunk_bytes: int):
    """Yield exact-sized int16 chunks from the mic, forever.

    arecord reports "overrun!!!" when the card moves faster than we read it. The
    old loop treated the resulting short read as end-of-stream and stopped. Here
    a short read just means "read more", and if arecord dies we start it again.
    """
    while True:
        proc = subprocess.Popen(['arecord', '-D', device, '-f', 'S16_LE', '-r', str(SR),
                                 '-c', '1', '-t', 'raw', '-q',
                                 '--buffer-time=500000', '--period-time=100000'],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        pending = bytearray()
        while True:
            data = proc.stdout.read(chunk_bytes - len(pending))
            if not data:
                break
            pending += data
            while len(pending) >= chunk_bytes:
                yield bytes(pending[:chunk_bytes])
                del pending[:chunk_bytes]
        proc.terminate()
        proc.wait()
        time.sleep(0.3)


def run_mic(det: Detector, device: str) -> None:
    print(f'listening on {device} — Ctrl-C to stop', flush=True)
    buf = np.zeros(WINDOW, np.int16)
    t0 = time.time()
    try:
        for chunk in mic_chunks(device, HOP * 2):
            buf = np.roll(buf, -HOP)
            buf[-HOP:] = np.frombuffer(chunk, np.int16)
            t1 = time.time()
            raw, smooth = det.push(buf)
            cost = (time.time() - t1) * 1000
            flag = '  <<< WAKE WORD' if smooth > det.threshold else ''
            print(f'{time.time() - t0:6.1f}s  raw {raw:.3f}  smooth {smooth:.3f}  {cost:.0f}ms{flag}',
                  flush=True)
    except KeyboardInterrupt:
        print('\nstopped')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/oi_sera.onnx')
    p.add_argument('--model-dir', default='models', help='where the feature models live')
    p.add_argument('--threshold', type=float, default=0.95)
    p.add_argument('--device', default='plughw:0,0', help='arecord device')
    p.add_argument('--wav', nargs='*', help='score these files instead of the mic')
    a = p.parse_args()

    ensure_models(a.model_dir)
    det = Detector(a.model, a.model_dir, a.threshold)
    if a.wav:
        run_wavs(det, a.wav)
    else:
        run_mic(det, a.device)


if __name__ == '__main__':
    main()
