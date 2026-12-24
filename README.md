# Real-Time Transcription

A command-line tool that listens to your microphone and prints what you say, using
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Transcription runs locally on your
CPU, an internet connection is only needed to download a model the first time you use it.

## Requirements

- Python 3 (developed on Python 3.14, Windows)
- A microphone
- On Linux, the PortAudio library (for example `sudo apt install libportaudio2`)

## Installation

```bash
git clone https://github.com/flaviosavianu/real-time-transcription-project.git
cd real-time-transcription-project
python -m venv .venv
```

Activate the virtual environment:

```bash
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS / Linux
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python audio_transcription.py
```

1. Choose a model from 1 to 5. Any other input selects `base.en`.
2. Stay quiet for about 1.5 seconds while the background noise is measured.
3. Speak. Each sentence is printed after a short pause.
4. Press `Ctrl+C` to stop.

### Models

| Choice | Model | Language |
|---|---|---|
| 1 | `tiny.en` | English |
| 2 | `base.en` (default) | English |
| 3 | `small.en` | English |
| 4 | `medium.en` | English |
| 5 | `large` | Multilingual, detected automatically |

Larger models are generally more accurate, but slower and use more memory.

## How it works

1. `sounddevice` captures 16 kHz mono audio in 100 ms blocks.
2. The volume of each block is compared with a threshold of 3x the measured background noise.
3. After roughly half a second of silence, the recorded speech is queued as one utterance.
4. A separate thread transcribes the queue, so recording continues in the meantime.

`SILENCE_DURATION`, at the top of `audio_transcription.py`, sets how long a pause ends a sentence.