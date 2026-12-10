#!/usr/bin/env python3
"""Home assistant on the Pi: "oi sera" -> speech -> text -> intent -> action -> reply.

    python assistant.py                    # full loop on the mic
    python assistant.py --wav command.wav  # run one file through it, no mic
    python assistant.py --controller mock  # pretend lamps, no Home Assistant

Pipeline:
    wake word (oi_sera.onnx) -> record until silence
    -> Zipformer ASR (sherpa-onnx, int8)
    -> Needle picks a device + on/off
    -> a controller from home/ actually does it
    -> spoken reply (TTS endpoint, streamed)

Which devices exist and which backend performs the action come from devices.json
(see home/registry.py). Ctrl-C stops it.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import time
import wave

import numpy as np

from home import live, registry, rules
from serve import TTS_URL, load_key, speak
from test_live import HOP, SR, WINDOW, Detector, mic_chunks

ASR_DIR = 'models/asr/sherpa-onnx-zipformer-en-2023-06-26'

COMMAND_SECONDS = 6.0
SILENCE_SECONDS = 0.8
SPEECH_RMS = 250        # above this we call it speech

# said the moment the wake word lands, so you know it is listening. Cached as
# wav files so it is instant - asking the TTS server takes ~2 s.
ACK_LINES = [
    'Yes?',
    'Yeah?',
    'Mm-hm?',
    'Go on.',
    'What is it?',
    'Listening.',
    "Oh, it's you.",
    'Yeah, boss?',
]
ACK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'acks')


def trim_silence(path: str, thresh: int = 200, keep: float = 0.08) -> None:
    """Cut the dead air off a clip. TTS pads ~1 s of silence, which we would wait through."""
    with wave.open(path) as w:
        params = w.getparams()
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    loud = np.flatnonzero(np.abs(data) > thresh)
    if len(loud) == 0:
        return
    pad = int(keep * SR)
    start = max(0, loud[0] - pad)
    end = min(len(data), loud[-1] + pad)
    with wave.open(path, 'wb') as w:
        w.setparams(params)
        w.writeframes(data[start:end].tobytes())


def generate_acks(key: str, voice: str) -> None:
    """Render the acknowledgements to wav once. Re-run with --gen-acks to redo."""
    os.makedirs(ACK_DIR, exist_ok=True)
    for i, text in enumerate(ACK_LINES):
        wav = os.path.join(ACK_DIR, f'ack_{i}.wav')
        if os.path.exists(wav):
            continue
        mp3 = wav[:-4] + '.mp3'
        payload = json.dumps({'model': 'kokoro', 'voice': voice, 'input': text,
                              'response_format': 'mp3'})
        subprocess.run(['curl', '-sNk', '--fail',
                        '-H', f'Authorization: Bearer {key}',
                        '-H', 'Content-Type: application/json',
                        '-d', payload, TTS_URL, '-o', mp3], check=True)
        subprocess.run(['mpg123', '-q', '--rate', str(SR), '-w', wav, mp3], check=True)
        os.remove(mp3)
        trim_silence(wav)
        print(f'   ack {i}: "{text}"', flush=True)


def play_ack(device: str) -> float:
    """Say a short cached word. Returns how long it took, so the mic can skip it."""
    files = sorted(glob.glob(os.path.join(ACK_DIR, 'ack_*.wav')))
    if not files:
        return 0.0
    path = random.choice(files)
    with wave.open(path) as w:
        duration = w.getnframes() / w.getframerate()
    subprocess.run(['aplay', '-D', device, '-q', path],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return duration


def load_asr(asr_dir: str):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=f'{asr_dir}/tokens.txt',
        encoder=f'{asr_dir}/encoder-epoch-99-avg-1.int8.onnx',
        decoder=f'{asr_dir}/decoder-epoch-99-avg-1.int8.onnx',
        joiner=f'{asr_dir}/joiner-epoch-99-avg-1.int8.onnx',
        num_threads=2, sample_rate=SR, feature_dim=80, decoding_method='greedy_search')


def transcribe(asr, audio: np.ndarray) -> str:
    stream = asr.create_stream()
    stream.accept_waveform(SR, audio.astype(np.float32) / 32768)
    asr.decode_stream(stream)
    return stream.result.text.strip()


def normalize(text: str) -> str:
    """The ASR writes in ALL CAPS and Needle finds no tool for that."""
    return text.lower() if text.isupper() else text


def record_command(chunks, skip: float = 0.0) -> np.ndarray | None:
    """Capture until the speaker stops for SILENCE_SECONDS. None if nothing was said.

    Takes the already-open mic stream. Opening a second arecord here deadlocks:
    the first one still owns the capture device, so the new stream delivers
    nothing and this waits forever.

    skip drops the first `skip` seconds, which is the arecord backlog recorded
    while the acknowledgement was playing.
    """
    audio = np.zeros(0, np.int16)
    started = False
    quiet = 0.0
    skipped = 0.0
    for chunk in chunks:
        if skipped < skip:
            skipped += HOP / SR
            continue
        piece = np.frombuffer(chunk, np.int16)
        audio = np.concatenate([audio, piece])
        rms = float(np.sqrt(np.mean(piece.astype(np.float32) ** 2)))
        if rms > SPEECH_RMS:
            started, quiet = True, 0.0
        elif started:
            quiet += HOP / SR
        state = 'speech' if started else 'waiting'
        print(f'\r   rec {len(audio) / SR:4.1f}s  level {rms:5.0f}  {state}      ',
              end='', flush=True)
        if (started and quiet > SILENCE_SECONDS) or len(audio) > COMMAND_SECONDS * SR:
            break
    print()
    return audio if started else None


def handle(text: str, watcher, controller, speak_reply) -> str:
    """Work out what to do, perform it through the controller, say something back."""
    quick = rules.match(text, watcher.groups)
    if quick:
        call = {'device': quick[0], 'action': quick[1]}
        calls, confidence = [call], None
        print('   matched: exact rule')
    else:
        result = watcher.agent.run(text)
        calls = [c for c in (result.get('results') or [])
                 if isinstance(c, dict) and 'error' not in c]
        confidence = result.get('confidence')
        call = calls[0] if calls else None

    targets, label = watcher.resolve(call['device']) if call else ([], '')

    if not targets:
        names = ', '.join(watcher.names + list(watcher.groups))
        reply = f'Sorry, I can only switch: {names}.'
    else:
        on = call['action'] == 'on'
        ok = True
        for d in targets:
            ok = controller.set_power(d, on) and ok
            print(f'   {d.entity_id} -> {"on" if on else "off"}')
        spoken = 'all the lights' if label.startswith('all') else f'the {label}'
        reply = (f'Turning {call["action"]} {spoken}.' if ok
                 else f'I could not reach {spoken}.')

    conf = 'n/a' if confidence is None else f'{confidence:.2f}'
    print(f'   calls  : {json.dumps(calls)}  (confidence {conf})')
    if targets:
        time.sleep(0.8)         # Home Assistant reports state a beat after the command
        states = [controller.is_on(d) for d in targets]
        print(f'   state  : {label} = '
              + ', '.join('on' if s else 'off' if s is False else '?unknown' for s in states))
    speak_reply(reply)
    return reply


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/oi_sera.onnx')
    p.add_argument('--model-dir', default='models')
    p.add_argument('--needle-dir', default='models/needle')
    p.add_argument('--generation', type=int, default=2, help='Needle generation (2 runs on the Pi)')
    p.add_argument('--threshold', type=float, default=0.85)
    p.add_argument('--device', default='plughw:0,0')
    p.add_argument('--voice', default='af_heart')
    p.add_argument('--wav', help='run this file through the whole pipeline instead of the mic')
    p.add_argument('--no-tts', action='store_true', help='print the reply instead of speaking it')
    p.add_argument('--no-acks', action='store_true', help='do not say anything when it starts listening')
    p.add_argument('--gen-acks', action='store_true', help='re-render the acknowledgement clips')
    p.add_argument('--controller', choices=('mock', 'ha'), help='force a backend (default: devices.json)')
    p.add_argument('--devices', help='path to devices.json')
    p.add_argument('--device-refresh', type=float, default=30.0,
                   help='seconds between live device-list checks')
    a = p.parse_args()

    config = registry.load_config(a.devices)
    controller = registry.build_controller(config, a.controller)
    print(f'backend : {type(controller).__name__}', flush=True)

    key = load_key()

    if a.gen_acks:
        generate_acks(key, a.voice)
    if not a.no_acks and not glob.glob(os.path.join(ACK_DIR, 'ack_*.wav')):
        print('rendering acknowledgements...', flush=True)
        generate_acks(key, a.voice)

    def reply(text: str) -> None:
        print(f'   reply  : {text}')
        if not a.no_tts:
            speak(text, key, a.device, a.voice).wait()

    print('loading ASR...', flush=True)
    asr = load_asr(ASR_DIR)
    print('loading Needle...', flush=True)
    watcher = live.DeviceWatcher(controller, f'{a.needle_dir}/needle{a.generation}.cact',
                                 a.generation, interval=a.device_refresh,
                                 pinned=registry.pinned_devices(config))
    print(f'devices : {len(watcher.names)} -> {watcher.names}', flush=True)

    if a.wav:
        with wave.open(a.wav) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            if w.getnchannels() > 1:
                audio = audio.reshape(-1, w.getnchannels()).mean(1).astype(np.int16)
        text = transcribe(asr, audio)
        print(f'   heard  : "{text}"')
        watcher.refresh_if_due()
        handle(normalize(text), watcher, controller, reply)
        return

    det = Detector(a.model, a.model_dir, a.threshold)
    print(f'listening on {a.device} — say "oi sera" then your command', flush=True)
    buf = np.zeros(WINDOW, np.int16)
    chunks = mic_chunks(a.device, HOP * 2)      # one stream for the whole session
    for chunk in chunks:
        buf = np.roll(buf, -HOP)
        buf[-HOP:] = np.frombuffer(chunk, np.int16)
        _, smooth = det.push(buf)
        if smooth <= a.threshold:
            print(f'\r{smooth:.3f} |{"#" * int(smooth * 40):<40}|', end='', flush=True)
            continue

        det.recent.clear()
        det.scores.clear()
        print(f'\n{time.strftime("%H:%M:%S")}  >>> wake word ({smooth:.2f}) — listening', flush=True)
        # the ack plays before recording starts, and its sound reaches the mic,
        # so skip exactly as long as it took plus the capture buffer
        ack = 0.0 if a.no_acks else play_ack(a.device)
        audio = record_command(chunks, skip=ack + 0.35 if ack else 0.0)
        if audio is None:
            print('   nothing said', flush=True)
            continue
        print(f'   captured {len(audio) / SR:.1f}s', flush=True)
        text = transcribe(asr, audio)
        print(f'   heard  : "{text}"', flush=True)
        watcher.refresh_if_due()
        handle(normalize(text), watcher, controller, reply)


if __name__ == '__main__':
    main()
