import soundfile as sf
import io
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
        recording_data = recording_data.astype(np.float32)

        rms = np.sqrt(np.mean(recording_data ** 2))
        print(f"--> Audio gain (RMS): {rms:.6f}", "✅ Signal detected." if rms > 1e-4 else "⚠️  No signal — check microphone.")

        return recording_data

    def playback_stream(self, audio_data: np.ndarray, sample_rate: int):
        sd.play(audio_data, samplerate=sample_rate)
        sd.wait()
        print("✅ Playback finished.")
