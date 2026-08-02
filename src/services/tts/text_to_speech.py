import re
import queue
import threading
import numpy as np
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?.])\s*")
_SENTINEL = object()


def _pipeline(generator_fn, queue_size=1):
    """
    Run a generator in a background thread, relaying its outputs through a
    bounded queue.Queue (Python's closest analog to a Go channel) so the
    consumer can process one item while the producer works on the next.
    """
    q = queue.Queue(maxsize=queue_size)

    def producer():
        try:
            for item in generator_fn():
                q.put(item)
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(_SENTINEL)

    threading.Thread(target=producer, daemon=True).start()

    while True:
        item = q.get()
        if item is _SENTINEL:
            return
        if isinstance(item, Exception):
            raise item
        yield item

class TextToSpeech:
    def __init__(self, model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cuda:0", dtype=torch.bfloat16):
        self.model = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map=device,
            dtype=dtype,
        )
        self.prompt_items = self._synthesize(x_vector_only_mode=True)

    def _synthesize(self, x_vector_only_mode=True):
        """
        Perform voice cloning by creating a voice clone prompt from reference audio and text.
        For current synthesize method, the reference audio and text are hardcoded to maintain the same voice.

        Args:
            x_vector_only_mode (bool): Whether to use x-vector only mode

        Returns:
            dict: Voice clone prompt items
        """
        audio_dataset_root = "/home/xeloreon/random-stuff/kaltsit-audio-datasets/"

        ref_audios = [
            # audio_dataset_root + "kaltsit-trust-tap-lines-partition/kaltsit-trust-tap-lines-part1.wav",
            # audio_dataset_root + "kaltsit-trust-tap-lines-partition/kaltsit-trust-tap-lines-part2.wav",
            # audio_dataset_root + "kaltsit-birthday-lines-partition/kaltsit-birthday-lines-part1.wav",
            audio_dataset_root + "kaltsit-birthday-lines-partition/kaltsit-birthday-lines-part2.wav",
            # audio_dataset_root + "kaltsit-birthday-lines-partition/kaltsit-birthday-lines-part3.wav",
            # audio_dataset_root + "kaltsit-birthday-lines-partition/kaltsit-birthday-lines-part4.wav",
            # audio_dataset_root + "kaltsit-birthday-lines-partition/kaltsit-birthday-lines-part5.wav",
        ]
        ref_texts  = [
            # "自身の仕事と責任には馴染んできたようだ",
            # "リーダーらしくなったな",
            # "これは君が決めた日付だろ",
            "この事実にどんな思い入れがあるかを聞くつもりはないし、君もあえて答える必要はない",
            # "ただ、君の選択がこの場所の存在に意味を与えてくれればそれでいい",
            # "もちろん、君が望むのであれば、私も祝福の言葉を送ろう"
            # "誕生日おめでとう"
        ]

        prompt_items = self.model.create_voice_clone_prompt(
            ref_audio=ref_audios,
            ref_text=ref_texts,
            x_vector_only_mode=x_vector_only_mode,
        )
        return prompt_items

    def speech_generation(self, text, language="Auto", output_path=None):
        print(f'processing speech for: {text}')
        """
        Generate speech using the voice clone data and input text.

        Args:
            text (str): The text to generate speech for
            language (str): Language for generation (default: "Auto")
            output_path (str, optional): If provided, save the audio to this file path

        Returns:
            tuple: (wav_data, sample_rate) where wav_data is numpy array
        """
        wavs, sr = self.model.generate_voice_clone(
            text=[text],
            language=[language],
            voice_clone_prompt=self.prompt_items,
        )

        # Return the first (and only) generated audio
        wav = wavs[0]
        if isinstance(wav, list):
            wav = np.concatenate(wav)

        if output_path:
            sf.write(output_path, wav, sr)

        return wav, sr

    def speech_generation_stream(self, text, language="Auto", pipelined=True):
        """
        Split text into sentences and generate speech for each one, yielding
        audio as soon as it's ready so playback can start before later
        sentences are synthesized.

        Args:
            text (str): The text to generate speech for
            language (str): Language for generation (default: "Auto")
            pipelined (bool): If True, synthesize the next sentence in a
                background thread while the caller consumes/plays the
                current one, instead of waiting for the consumer between
                sentences.

        Yields:
            tuple: (wav_data, sample_rate) for each sentence, in order
        """
        def _generate():
            sentences = [s for s in _SENTENCE_BOUNDARY.split(text.strip()) if s]
            for sentence in sentences:
                yield self.speech_generation(sentence, language=language)

        if not pipelined:
            yield from _generate()
            return

        yield from _pipeline(_generate)
