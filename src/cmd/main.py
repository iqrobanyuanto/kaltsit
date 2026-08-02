from services.main_kaltsit.chat_model import KaltsitInference
from services.stt.speech_to_text import SpeechToText
from services.tts.text_to_speech import TextToSpeech
from services.audio_stream.audio_stream import AudioStream

def main():
    samplerate = 16000
    channels = 1

    audio_stream = AudioStream()
    stt = SpeechToText()
    tts = TextToSpeech()
    brain = KaltsitInference()

    try:
        while True:
            try:
                recording = audio_stream.listen_and_record(samplerate, channels)

                input_text = stt.transcribe(recording)
                print(f"input: {input_text}")

                response = brain.generate_response_sync(input_text)
                print(f"\nKaltsit: {response}")

                for wav, sr in tts.speech_generation_stream(text=response):
                    audio_stream.playback_stream(wav, sr)
            except Exception as e:
                print(f"\nError: {e}")
                print("Please try again.")
    except KeyboardInterrupt:
        print("\nExiting, bye!")

if __name__ == "__main__":
    main()
