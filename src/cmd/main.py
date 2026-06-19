# from services.main_kaltsit.chat_model import GemmaInference
# from services.stt.speech_to_text import SpeechToText
# from services.tts.text_to_speech import TextToSpeech
from services.audio_stream.audio_stream import AudioStream

def main():
    try:
        # stream
        samplerate = 16000
        duration = 5  # seconds
        channels = 1
        audio_stream = AudioStream()
        recording = audio_stream.record_stream(duration, samplerate, channels)
        audio_stream.playback_stream(recording, samplerate)
        
        # # sst
        # stt = SpeechToText()
        # input_text = stt.transcribe("Recording.wav")
        
        # # brain inference
        # response = GemmaInference().generate_response_sync(input_text)
        # print(f"\nKaltsit: {response}")

        # # tts
        # tts = TextToSpeech()
        # tts.speech_generation(response, output_path="output.wav")
    except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")

if __name__ == "__main__":
    main()
