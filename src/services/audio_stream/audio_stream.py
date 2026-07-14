import io
import soundfile as sf
import numpy as np
import sounddevice as sd

class AudioStream:

    def input_stream(self, source_path_or_stream):
        if isinstance(source_path_or_stream, str):
            print("--> Reading from File Path...")
            audio_data, samplerate = sf.read(source_path_or_stream)
            return audio_data, samplerate
        
        elif hasattr(source_path_or_stream, 'seek'): 
            print("--> Reading from Stream Buffer...")
            audio_data, samplerate = sf.read(source_path_or_stream)
            return audio_data, samplerate
            
        else:
            raise TypeError("Unsupported input type for InputStream. Must be str (path) or file-like object.")

    def output_stream(self, audio_data: np.ndarray, samplerate: int) -> io.BytesIO:
        output_stream = io.BytesIO()
        sf.write(output_stream, audio_data, samplerate=samplerate)
        output_stream.seek(0)
        print("--> Audio data successfully written to output stream buffer.")
        return output_stream

    def record_stream(
        self,
        duration_seconds: int = 5,
        sample_rate: int = 16000,
        channels: int = 1
    ) -> np.ndarray:
        """
        Records audio from the default microphone and returns it as an in-memory stream buffer.
        """
        print(f"\n🎤 Starting Microphone Recording for {duration_seconds} seconds...")

        recording_data = sd.rec(
            int(duration_seconds * sample_rate),
            samplerate=sample_rate,
            channels=channels
        )
        sd.wait()
        recording_data = recording_data.astype(np.float32).squeeze()

        rms = np.sqrt(np.mean(recording_data ** 2))
        print(f"--> Audio gain (RMS): {rms:.6f}", "✅ Signal detected." if rms > 1e-4 else "⚠️  No signal — check microphone.")

        return recording_data

    def playback_stream(self, audio_data: np.ndarray, sample_rate: int):
        sd.play(audio_data, samplerate=sample_rate)
        sd.wait()
        print("✅ Playback finished.")

    def listen_and_record(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_duration: float = 0.1,
        silence_threshold: float = 0.009,
        silence_duration: float = 1.8,
        max_duration: float = 30.0,
        warmup_duration: float = 2.0,
    ) -> np.ndarray:
        """
        Continuously listens on the microphone, waits until it detects
        speech (RMS above silence_threshold), records it, then stops once
        silence_duration seconds of silence follow. Returns the recorded
        speech only (leading/trailing silence excluded).
        """
        chunk_size = int(chunk_duration * sample_rate)
        silence_chunks_needed = max(1, int(silence_duration / chunk_duration))
        max_chunks = max(1, int(max_duration / chunk_duration))
        warmup_chunks = max(0, int(warmup_duration / chunk_duration))

        print("\n🎤 Listening... (waiting for speech)")

        recorded_chunks = []
        is_speaking = False
        silence_run = 0

        with sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
        ) as stream:
            for _ in range(warmup_chunks):
                stream.read(chunk_size)

            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_size)
                chunk = chunk.astype(np.float32).squeeze()

                rms = np.sqrt(np.mean(chunk ** 2))
                print(f"RMS --> {rms}")
                has_sound = rms > silence_threshold

                if not is_speaking:
                    if has_sound:
                        print("--> Speech detected, recording...")
                        is_speaking = True
                        silence_run = 0
                        recorded_chunks.append(chunk)
                    continue

                recorded_chunks.append(chunk)
                if has_sound:
                    silence_run = 0
                else:
                    silence_run += 1
                    if silence_run >= silence_chunks_needed:
                        print("--> Silence detected, stopping recording.")
                        break

        if not recorded_chunks:
            return np.array([], dtype=np.float32)

        return np.concatenate(recorded_chunks)
