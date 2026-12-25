from faster_whisper import WhisperModel
# using Silero to tell speech apart from other sounds
from faster_whisper.vad import get_vad_model
import sounddevice as sd
import queue
import numpy as np
import threading


# Sample rate: 16000 audio samples per second
FS = 16000
# Samples in each block of audio, about 0.1 seconds
BLOCK_SIZE = 1536
# A sentence ends after this many blocks without speech, about 0.6 seconds
SILENCE_BLOCKS = 6
# A sentence is also ended when it reaches this many blocks, about 15 seconds
MAX_BLOCKS = 156
# When speech starts, keep the newest block and the 3 before it, so the first word is not cut
START_BLOCKS = 4
# Silero checks this many recent blocks at a time, about 1 second of audio
RECENT_BLOCKS = 10
# At most this many sentences can wait to be transcribed, so a slow model can't fall too far behind
MAX_WAITING = 5

MODEL_NAMES = {
    "1": "tiny.en",
    "2": "base.en",
    "3": "small.en",
    "4": "medium.en",
    "5": "large",
}

class TranscriptionEngine:
    def __init__(self, model_name):
        # Blocks of audio from the microphone, with no size limit so that no audio is lost
        self.raw_audio_queue = queue.Queue()
        # Sentences waiting to be transcribed, send_sentence() applies the MAX_WAITING limit
        self.transcription_queue = queue.Queue()
        self.vad = get_vad_model()
        print(f"Loading {model_name}...")
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        print("Ready.\n")

    # Called automatically by sounddevice on its own thread each time a new block is ready
    # indata = the audio, status = problems
    def audio_callback(self, indata, frame_count, time_info, status):
        if status:
            print(f"[Audio warning] {status}")
        # Store a copy because sounddevice reuses the memory of indata for the next block
        self.raw_audio_queue.put(indata.copy())

    # Returns True if someone is speaking in the newest block
    def is_speech(self, recent):
        # Join the recent blocks into one flat list of samples
        audio = np.concatenate(recent).flatten()
        # Silero gives a score from 0 to 1 for every 512 samples, so 3 scores per block
        scores = self.vad(audio)
        # The last 3 scores belong to the newest block, and a score above 0.5 means speech
        return scores[-3:].max() > 0.5

    # Hands a finished sentence over to the transcriber thread
    def send_sentence(self, sentence):
        if self.transcription_queue.qsize() < MAX_WAITING:
            self.transcription_queue.put(np.concatenate(sentence).flatten())
        else:
            print("[Warning] Transcription queue full — dropping sentence (Whisper is behind)")

    # Groups the blocks into sentences until the user decides to stop the program
    def record(self):
        # The most recent blocks, needed by the speech detector
        recent = []
        # Blocks of the sentence being spoken right now, empty if nobody is speaking
        sentence = []
        silent_blocks = 0
        print("Speak now (Ctrl+C to stop)\n")
        # Keep listening until users stops program
        try:
            while True:
                # Try to get the next block of audio
                try:
                    # Wait 0.1 s at most, so that stop command is noticed quickly
                    data = self.raw_audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                # Add the new block to the recent ones
                recent.append(data)
                # Remove the oldest block if there are more than RECENT_BLOCKS
                recent = recent[-RECENT_BLOCKS:]
                speech = self.is_speech(recent)
                if speech:
                    silent_blocks = 0
                else:
                    silent_blocks += 1
                # A sentence is already in progress
                if sentence:
                    # Add the new block to it
                    sentence.append(data)
                # No sentence in progress, but someone just started speaking
                elif speech:
                    # Start a new sentence, including the moment just before the speech
                    sentence = recent[-START_BLOCKS:]

                paused = silent_blocks >= SILENCE_BLOCKS
                too_long = len(sentence) >= MAX_BLOCKS
                # The sentence is finished
                if sentence and (paused or too_long):
                    self.send_sentence(sentence)
                    sentence = []
                    # Forget the blocks already sent, so the next sentence does not repeat them
                    if too_long:
                        recent = []
        except KeyboardInterrupt:
            print("\nStopped.")

        # Add the blocks that were recorded but not processed yet
        while not self.raw_audio_queue.empty():
            sentence.append(self.raw_audio_queue.get())
        # Send what was said so far, even if many sentences are already waiting, so it is not lost
        if sentence:
            self.transcription_queue.put(np.concatenate(sentence).flatten())

    # Turns finished sentences into text (runs in its own thread)
    def transcriber(self):
        while True:
            # Wait for the next sentence
            audio_np = self.transcription_queue.get()
            if audio_np is None:
                break
            # Try to transcribe, so that an error in one sentence does not stop the others
            try:
                # Returns the pieces of text
                segments, _ = self.model.transcribe(
                    audio_np,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                text = ""
                for segment in segments:
                    text += segment.text
                text = text.strip()
                if text:
                    print(text)
            except Exception as e:
                print(f"[Transcription error] {e}")

    def run(self):
        transcriber_thread = threading.Thread(target=self.transcriber, daemon=True)
        transcriber_thread.start()
        # Open the microphone, "with" closes it automatically when record() ends
        with sd.InputStream(
            samplerate=FS,
            channels=1,
            dtype="float32",
            callback=self.audio_callback,
            blocksize=BLOCK_SIZE,
        ):
            self.record()

        # Tell the transcriber that no more sentences are coming
        self.transcription_queue.put(None)
        # Up to 30 seconds to complete the sentences still waiting
        transcriber_thread.join(timeout=30)


def main():
    print("1. tiny  2. base  3. small  4. medium  5. large")
    choice = input("Model (1-5): ").strip()
    model_name = MODEL_NAMES.get(choice, "base.en")
    engine = TranscriptionEngine(model_name)
    engine.run()

if __name__ == "__main__":
    # Start the program
    main()
