# sera wake word

A wake word model for **"oi sera"**, trained by fine-tuning a shipped
[openWakeWord](https://github.com/dscripka/openWakeWord) head instead of
training from scratch.

Runs on a Raspberry Pi Zero 2 W. The model is 838 KB.

## How it works

```
audio -> mel spectrogram -> frozen Google speech embedding -> 16x96 numbers -> small head -> 0..1 score
```

- The embedding model is pretrained and **frozen**. We never train it.
- The head is `1536 -> 128 -> 128 -> 1` (~213k parameters), dropout after both blocks.
- That head is **warm-started** from the shipped `hey_jarvis` head, which already
  knows what speech that is *not* the wake word sounds like. This was the single
  biggest quality gain: same data, ~35x fewer false triggers at the quiet end of
  the curve.
- Fine-tuning then teaches it "oi sera" using a few hundred samples.

## Results

Measured on 11 hours of ordinary speech (no wake word in it) plus 12 of the
speaker's takes held out from training:

| threshold | recall | false fires / hour |
|---|---|---|
| 0.90 | 100% | 1.55 |
| **0.95** | **100%** | **0.73** |
| 0.97 | 92% | 0.55 |
| 0.99 | 75% | 0.00 |

Numbers move between runs (dropout makes each run land on slightly different
weights): expect 91–100% recall and 0.2–2.8 false fires/hour around the 0.95
threshold. The 12-take test set is small, so treat these as directional.

On the Pi itself, scored over all 40 of the speaker's takes and all 40 negatives:

| threshold | positives | negatives firing |
|---|---|---|
| 0.95 | 33/40 | 0/40 |
| **0.85** | **37/40** | **0/40** |
| 0.80 | 37/40 | 1/40 |

## Run on the Pi

```bash
python serve.py --threshold 0.85      # listen, then speak a random greeting
python serve.py --say "test"          # just speak, to check the voice
python test_live.py --wav take.wav    # score a file instead
```

Both read `models/oi_sera.onnx`. The two feature models download themselves on
first run. `serve.py` needs ~35 ms per 80 ms of audio, so it keeps up on a Pi
Zero 2 W.

`serve.py` generates its reply with a TTS endpoint and pipes it straight into
`mpg123`, so sound starts while the rest is still downloading. Point it at your
own service with `SERA_TTS_KEY` (or a `.tts_key` file) and edit `TTS_URL`,
`HELLOS`, and `--voice` at the top of the file. No key is committed.

## Assistant

`assistant.py` joins the pieces: wake word -> command -> action -> spoken reply.

```bash
python assistant.py                    # mic
python assistant.py --wav command.wav  # one file through the whole pipeline
python assistant.py --no-tts           # print replies instead of speaking
```

- Speech to text: Zipformer-EN int8 via `sherpa-onnx`, ~0.5x realtime on the Pi.
- On the wake word it says a short cached clip ("Yes?", "Mm-hm?", "Oh, it's you.")
  so you know it is listening, then records. `--gen-acks` re-renders them,
  `--no-acks` turns them off.
- Intent: Cactus Needle picks one device and an on/off action. Anything else gets
  an empty call and a spoken refusal.
- The action is performed by a controller (see Devices below), so the assistant
  never talks to Home Assistant directly.
- Needle generation 3 has no published engine for arm64 Linux, so this uses
  generation 2 (`needle2.cact`). Tools must be defined at module level — Needle
  ignores tools created inside a function, and it finds no tool for ALL-CAPS
  input, which is exactly what the ASR emits.

Extra deps: `pip install sherpa-onnx cactus-needle`, plus the ASR model
(`sherpa-onnx-zipformer-en-2023-06-26`) and `needle download needle2`.

## Devices

`devices.json` (next to `assistant.py`) picks the backend. With nothing else in
it, the device list comes live from Home Assistant:

```json
{
  "controller": "ha",
  "url": "https://homeassistant.app.magika",
  "insecure": false
}
```

- Every light and switch is usable, named by its friendly name, translated to
  English where `home/naming.py` knows the words (add your own there).
- The list is re-checked every 30 s (`--device-refresh`). Add a lamp in Home
  Assistant and it is controllable without a restart.
- Pin specific devices if you want fixed spoken names:

```json
{"controller": "ha", "devices": [{"name": "bedroom lamp", "entity_id": "light.x"}]}
```

- Token: `~/.ha_token` or `$HA_TOKEN`. `python scripts/ha_discover.py --english --write`
  lists what HA exposes and writes a pinned `devices.json` if you prefer that.
- Certificates are checked. If HA uses a private CA, install the root in
  `/usr/local/share/ca-certificates/` and run `update-ca-certificates`; only then
  fall back to `"insecure": true`.

Adding another backend means implementing three methods from `home/base.py`
(`list_devices`, `set_power`, `is_on`) and one branch in `home/registry.py`.
The wake word, ASR, intent model and TTS stay untouched.

## Install

```bash
git clone https://github.com/hrnph/sera_wakeword_optimization
cd sera_wakeword_optimization
pip install -r requirements.txt
git clone --depth 1 https://github.com/dscripka/piper-sample-generator /content/piper
```

The TTS sampler (Piper) is a git checkout, not a pip package, and it needs
`libespeak-ng1` on Linux:

```bash
sudo apt-get install -y libespeak-ng1
```

## Train

```bash
python scripts/make_features.py --positive data/positive --negative data/negative --out data
python scripts/train.py
```

`train.py` will:

1. download the 17 GB feature corpus and the 11 h benchmark (once)
2. generate 6,000 "oi sera" clips with Piper
3. compute features for them
4. fine-tune the head from `hey_jarvis`
5. print the recall / false-fire table
6. write `models/oi_sera.onnx`

Everything tunable is in `sera/config.py`.

## Record your own data

`scripts/record_dataset.py` is a keyboard-driven recorder for the Pi. It saves
16 kHz stereo WAVs into `~/sera-dataset/{positive,negative}/`.

```
1 = record positive   2 = record negative   Enter = submit & exit
a = playback          Enter = save         q = discard
```

Aim for 40+ takes of each, in different rooms and at different distances.

## Files

```
sera/config.py      every knob (data counts, dropout, lr, steps, threshold)
sera/assets.py      download the corpus and benchmark
sera/synth.py       generate clips with Piper
sera/features.py    audio -> 16x96 features
sera/data.py        datasets, take-level split, corpus negatives
sera/model.py       the head + warm start from a shipped openWakeWord model
sera/train.py       Lightning module + training loop
sera/evaluate.py    recall and false fires per hour
sera/export.py      ONNX export
scripts/            command line entry points
models/             trained weights
```

## License

MIT. Built on openWakeWord (Apache-2.0).
