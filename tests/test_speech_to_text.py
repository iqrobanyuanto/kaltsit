import sys
from pathlib import Path

# --- PATH INJECTION ---
# We assume the test file is in 'tests/unit_test/', so we go up TWO levels 
# to reach the root directory (the one that contains the 'src' folder).
# Path(__file__) -> points to test_speech_to_text.py
# .parent -> points to tests/unit_test
# .parent -> points to tests
# .parent -> points to the Project Root (kaltsit-code)
ROOT_DIR = Path(__file__).resolve().parent.parent 

# Add the Root Directory to sys.path
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# --- ABSOLUTE IMPORT (Now guaranteed to work!) ---
# We can now confidently say: "Look in the root directory, find 'src', etc."
print(ROOT_DIR)
from src.services.stt.speech_to_text import SpeechToText

# --- Configuration ---
# IMPORTANT: Update this path to point to an actual audio file 
# (e.g., 'assets/audio/test_audio.wav') that you want to transcribe.
MOCK_AUDIO_FILE = "kaltsit-trust-tap-lines.wav"

def test_speech_to_text_transcription_success():
    """
    Tests the core transcription method. This test expects the 
    transcription process to run without crashing and print text.
    """
    print("\n--- Running test_speech_to_text_transcription_success ---")
    
    # 1. Instantiate the class
    stt_processor = SpeechToText()
    print("✅ Test Setup: SpeechToText class successfully instantiated.")
    
    # 2. Call the transcribe method
    print(f"➡️ Test Action: Transcribing audio file at: {MOCK_AUDIO_FILE}")
    
    # We use a try/except block to capture test outcomes
    try:
        # The transcribe method prints the result directly to stdout, 
        # which is what testing frameworks usually capture.
        stt_processor.transcribe(MOCK_AUDIO_FILE)
        
        print("✅ Test Result: Transcription executed successfully.")
        # In a real framework (like pytest), this successful execution 
        # would mark the test as PASSED.
        
    except FileNotFoundError:
        print("❌ Test Result: FAILED! FileNotFoundError.")
        print(f"   Reason: Could not find the audio file at '{MOCK_AUDIO_FILE}'.")
        # This test explicitly fails because the path was wrong.
        assert False, f"Audio file not found at {MOCK_AUDIO_FILE}" 
    except Exception as e:
        print("❌ Test Result: FAILED! An unexpected error occurred.")
        print(f"   Error Details: {type(e).__name__}: {e}")
        # This test explicitly fails because the transcription logic broke.
        assert False, f"Transcription failed with {type(e).__name__}: {e}"
    
    print("------------------------------------------------------\n")


if __name__ == "__main__":
    # When running this file directly, we execute the main test function
    print(">>> Running Test Suite for SpeechToText <<<")
    test_speech_to_text_transcription_success()
    print(">>> All tests completed <<<")