from faster_whisper import WhisperModel
import sounddevice as sd
import queue
import numpy as np
import threading


FS = 16000
BLOCK_SIZE = 1600
SILENCE_DURATION = 0.5

MODEL_NAMES = {
    "1": "tiny.en",
    "2": "base.en",
    "3": "small.en",
    "4": "medium.en",
    "5": "large",
}


class TranscriptionEngine:
    def __init__(self, model_name: str):
        self.raw_audio_queue: queue.Queue = queue.Queue()
        self.transcription_queue: queue.Queue = queue.Queue(maxsize=5)
        self.silence_threshold: float = None
        self._stop_event = threading.Event()

        print(f"Loading {model_name}...")
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        print("Ready.\n")

    def calibrate_noise_floor(self, duration: float = 1.5):
        print("Calibrating noise floor — please be quiet...")
        num_blocks = int(FS * duration / BLOCK_SIZE)
        energy_readings = []

        for _ in range(num_blocks):
            data = self.raw_audio_queue.get()
            energy_readings.append(np.mean(data ** 2))

        noise_floor = np.mean(energy_readings)
        self.silence_threshold = noise_floor * 3
        print(f"Noise floor: {noise_floor:.6f}  →  threshold set to: {self.silence_threshold:.6f}")
        print("Speak now (Ctrl+C to stop)\n")

    def audio_callback(self, indata, frame_count, time_info, status):
        if status:
            print(f"[Audio warning] {status}")
        self.raw_audio_queue.put(indata.copy())

    def record(self):
        buffer = []
        silence_counter = 0.0
        voice_active = False

        self.calibrate_noise_floor()

        while not self._stop_event.is_set():
            try:
                data = self.raw_audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            average_volume = np.mean(data ** 2)
            is_silence = average_volume < self.silence_threshold

            if is_silence:
                if voice_active:
                    silence_counter += BLOCK_SIZE / FS
            else:
                silence_counter = 0.0
                voice_active = True

            if voice_active:
                buffer.append(data)

            if voice_active and silence_counter > SILENCE_DURATION:
                silence_blocks = int(silence_counter / (BLOCK_SIZE / FS))
                if silence_blocks > 0 and silence_blocks < len(buffer):
                    buffer = buffer[:-silence_blocks]

                full_audio = np.concatenate(buffer).flatten().astype(np.float32)

                try:
                    self.transcription_queue.put_nowait(full_audio)
                except queue.Full:
                    print("[Warning] Transcription queue full — dropping utterance (Whisper is behind)")

                buffer = []
                silence_counter = 0.0
                voice_active = False

    def transcriber(self):
        while True:
            try:
                audio_np = self.transcription_queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if audio_np is None:
                break

            try:
                segments, _ = self.model.transcribe(
                    audio_np,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                full_text = "".join(segment.text for segment in segments)
                if full_text.strip():
                    print(full_text.strip())
            except Exception as e:
                print(f"[Transcription error] {e}")

    def stop(self):
        self._stop_event.set()

    def run(self):
        transcriber_thread = threading.Thread(target=self.transcriber, daemon=True)
        transcriber_thread.start()
        record_thread = threading.Thread(target=self._run_record_inside_stream, daemon=True)
        record_thread.start()

        try:
            while record_thread.is_alive():
                record_thread.join(timeout=0.2)
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            self.stop()
            transcriber_thread.join(timeout=3)

    def _run_record_inside_stream(self):
        with sd.InputStream(
            samplerate=FS,
            channels=1,
            dtype="float32",
            callback=self.audio_callback,
            blocksize=BLOCK_SIZE,
        ):
            self.record()


def main():
    print("1. tiny  2. base  3. small  4. medium  5. large")
    choice = input("Model (1-5): ").strip()
    model_name = MODEL_NAMES.get(choice, "base.en")
    engine = TranscriptionEngine(model_name)
    engine.run()


if __name__ == "__main__":
    main()