#!/usr/bin/env python3
"""Zero-shot samples from other open models, same sentences and reference clip.

usage: .venv-qwen/bin/python eval/bakeoff.py qwen
       .venv-zonos/bin/python eval/bakeoff.py zonos

The calls follow each model card on Hugging Face.
"""
import sys

import torch

from common import SAMPLES, items, reference


def qwen():
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel
    ref = reference()
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0",
                                      dtype=torch.bfloat16, attn_implementation="sdpa")
    prompt = m.create_voice_clone_prompt(ref_audio=ref["audio"], ref_text=ref["text"],
                                         x_vector_only_mode=False)

    def speak(text, dst):
        wavs, sr = m.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompt)
        sf.write(dst, wavs[0], sr)
    return speak


def zonos():
    from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration
    ref, mid = reference(), "Zyphra/ZONOS3-Mini"
    proc = AutoProcessor.from_pretrained(mid, device_map="auto")
    m = Zonos3MiniForConditionalGeneration.from_pretrained(mid, device_map="auto")

    def speak(text, dst):
        conv = [{"role": "user", "content": [{"type": "audio", "path": ref["audio"]},
                                             {"type": "text", "text": text}]}]
        x = proc.apply_chat_template(conv, tokenize=True, return_dict=True,
                                     processor_kwargs={"language": "en"}).to(m.device)
        out = m.generate(**x, return_dict_in_generate=True)
        proc.save_audio(proc.decode(out.audio_sequences, out.sequences), str(dst))
    return speak


if __name__ == "__main__":
    which = sys.argv[1]
    speak = {"qwen": qwen, "zonos": zonos}[which]()
    out = SAMPLES / f"zeroshot_{which}"
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, text) in enumerate(items()):
        if not (out / f"{name}.wav").exists():
            torch.manual_seed(1000 + i)
            speak(text, out / f"{name}.wav")
    print("done", out)
