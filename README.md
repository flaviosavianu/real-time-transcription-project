# Real-Time Transcription

A command-line program that listens to the microphone and displays spoken words as text in the
terminal.

It is based on [faster-whisper](https://github.com/SYSTRAN/faster-whisper), a faster version of
OpenAI's Whisper model. All audio is processed locally and is never sent to an external service. An
internet connection is only required for installation and for downloading a model the first time it is
used.

## Requirements

- Python 3 (developed with Python 3.14 on Windows)
- A microphone
- On Linux, PortAudio may also be required: `sudo apt install libportaudio2`

## Installation

Download the project and create a virtual environment:

```bash
git clone https://github.com/flaviosavianu/real-time-transcription-project.git
cd real-time-transcription-project
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

On macOS and Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python audio_transcription.py
```

Select a model, wait for the "Speak now" message, and begin speaking. Each sentence is displayed
shortly after a pause.

To stop the program, press `Ctrl+C`. A sentence that is still in progress is transcribed before the
program closes.

### Choosing a model

`base.en` is a good starting point. Larger models are usually more accurate, but they are slower and
use more memory.

| Number | Model | Language |
|---|---|---|
| 1 | `tiny.en` | English |
| 2 | `base.en` | English |
| 3 | `small.en` | English |
| 4 | `medium.en` | English |
| 5 | `large` | Multiple languages, detected automatically |

Any other input selects `base.en`.

## How it works

The program records audio in short blocks of about 0.1 seconds. For each block, a small model called
Silero determines whether someone is speaking.

A pause of about 0.6 seconds marks the end of a sentence. The sentence is then passed to Whisper, which
converts it to text. Transcription runs in the background, so recording continues without interruption.

The length of the pause can be adjusted by changing `SILENCE_BLOCKS` at the top of
`audio_transcription.py`. Each block represents about 0.1 seconds.

## Limitations

- Text is displayed after a pause, not word by word during speech.
- Speech that continues for about 15 seconds without a pause is split at that point, which may
  occasionally cut a word.
- If five sentences are already waiting to be transcribed, new ones are skipped and a warning is
  displayed. Selecting a smaller model usually resolves this.
- After `Ctrl+C`, the program allows up to 30 seconds to finish the remaining sentences. Any that are
  not completed in that time are lost.
