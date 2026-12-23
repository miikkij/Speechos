import type { ModelOption, ModelOptionsResponse } from "@/lib/api";
import type { UiLanguage } from "@/lib/i18n";

/**
 * Finnish descriptions for the API's model options. The API sends English labels such as
 * "Whisper Large v3 (best accuracy)": the name before the bracket is used as it is, the rest is looked up here.
 * A model missing from this list shows the API's English description.
 */
const NOTES_FI: Record<string, string> = {
    "faster-whisper|tiny": "nopein, epätarkin",
    "faster-whisper|base": "nopea, perustarkkuus",
    "faster-whisper|small": "tasapaino nopeuden ja tarkkuuden välillä",
    "faster-whisper|medium": "tarkka, hitaampi",
    "faster-whisper|turbo": "nopea ja tarkka",
    "faster-whisper|large-v3": "tarkin",
    "faster-whisper|Systran/faster-distil-whisper-large-v3": "nopea, vain englanti",
    "faster-whisper|Finnish-NLP/whisper-large-finnish-v3": "tarkin yleiskieliseen puheeseen",
    "faster-whisper|GAIK-project/whisper-large-v3-fi-dialects": "tarkin murteisiin, kirjoittaa yleiskieltä",
    "whisperx|large-v3": "sanatason aikaleimat",
    "vosk|vosk-model-small-en-us-0.15": "englanti, 40 Mt, toimii prosessorilla",
    "vosk|vosk-model-en-us-0.22": "englanti, 1,8 Gt, tarkempi",
    "moonshine|moonshine/tiny": "hyvin pieni ja nopea",
    "moonshine|moonshine/base": "monikielinen",
    "nemo|nvidia/parakeet-tdt-0.6b-v3": "näytönohjain, 25 Euroopan kieltä, nopein",
    "nemo|nvidia/parakeet-tdt-1.1b": "vain näytönohjaimella",
    "nemo|nvidia/canary-qwen-2.5b": "vain näytönohjaimella, erittäin tarkka",
    "nemo|nvidia/canary-1b-v2": "näytönohjain, 25 kieltä",
    "granite-speech|ibm-granite/granite-speech-4.1-2b": "näytönohjain, tarkka",
    "wav2vec2-stt|facebook/wav2vec2-base-960h": "englanti, pieni",
    "wav2vec2-stt|facebook/wav2vec2-large-960h": "englanti, suurempi",

    "piper|en_US-lessac-medium": "englannin oletusääni, nopein",
    "piper|fi_FI-harri-medium": "suomi, nopea, toimii prosessorilla",
    "piper|fi_FI-harri-low": "suomi, nopein",
    "supertonic|supertonic-3": "suomi ja 30 muuta kieltä, 10 ääntä, toimii prosessorilla",
    "kokoro|default": "englanti, paras laatu kokoonsa nähden",
    "kitten|KittenML/kitten-tts-nano-0.8-fp32": "englanti, hyvin pieni",
    "chatterbox-fi|sample": "suomi, äänen kloonaus, näytönohjain",
    "chatterbox|multilingual": "suomi ja 22 muuta kieltä, äänen kloonaus",
    "chatterbox|english": "englanti, äänen kloonaus",
    "bark|suno/bark": "myös musiikkia ja tehosteita, hidas",
    "bark|suno/bark-small": "nopeampi, heikompi laatu",
    "espeak|en": "robottimainen, välitön",
    "espeak|fi": "robottimainen, välitön",
    "vibevoice|vibevoice/VibeVoice-1.5B": "pitkä puhe, monta puhujaa",
    "qwen3-tts|Qwen3-TTS-0.6B": "tunteen ohjaus",
    "xtts|xtts_v2": "17 kieltä, ei suomea, äänen kloonaus",
    "chattts|default": "keskusteleva puhe",
    "melotts|EN": "nopea, englanti",
    "orpheus|orpheus-3b": "tunteikas puhe",
    "fish-speech|fishaudio/openaudio-s1-mini": "äänen kloonaus, ei kaupalliseen käyttöön",
    "fish-speech|fish-speech-1.5": "äänen kloonaus",
    "cosyvoice|FunAudioLLM/Fun-CosyVoice3-0.5B-2512": "äänen kloonaus lyhyestä näytteestä",
    "cosyvoice|cosyvoice-300m": "äänen kloonaus lyhyestä näytteestä",
    "parler|parler-tts-mini-v1": "ääni kuvaillaan sanoin",

    "emotion2vec|iic/emotion2vec_base_finetuned": "suositus",
    "emotion2vec|iic/emotion2vec_plus_large": "tarkin",
    "wav2vec2-ser|ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition": "8 tunnetta, englanti",
    "wav2vec2-ser|Dpngtm/wav2vec2-emotion": "7 tunnetta",
    "wav2vec2-ser|r-f/wav2vec-english-speech-emotion-recognition": "7 tunnetta, englanti",
    "hubert-ser|superb/hubert-large-superb-er": "englanti",
    "wavlm-ser|3loi/SER-Odyssey-Baseline-WavLM-Multi-Fused": "vireys, sävy ja hallinta",
    "wav2small|audeering/wav2small": "hyvin pieni; vireys, sävy ja hallinta",

    "nemotron|nvidia/Nemotron-3-Diarization": "suositus, enintään 8 puhujaa",
    "pyannote|pyannote/speaker-diarization-community-1": "vaatii Hugging Face -tunnuksen",
    "pyannote|pyannote/speaker-diarization-3.1": "vaatii Hugging Face -tunnuksen, vanhempi",
    "sortformer|nvidia/diar_streaming_sortformer_4spk-v2": "näytönohjain, enintään 4 puhujaa",
    "sortformer|nvidia/diar_sortformer_4spk-v1": "näytönohjain, enintään 4 puhujaa, vanhempi",
    "speechbrain|spkrec-ecapa-voxceleb": "vertaa ääniä toisiinsa",
    "resemblyzer|dvector": "kevyt, epätarkempi",

    "silero|v5": "oletus, kevyt",
    "pyannote-vad|pyannote/segmentation-3.0": "vaatii Hugging Face -tunnuksen",
};

const NAMES_FI: Record<string, string> = {
    Disabled: "Ei käytössä",
    "Same model as other languages": "Sama malli kuin muille kielille",
};

export interface ModelText {
    name: string;
    note: string;
    docker: boolean;
}

export const modelKey = (option: { engine: string; model: string }): string => `${option.engine}|${option.model}`;

export function describeModel(option: ModelOption, ui: UiLanguage): ModelText {
    const docker = option.label.startsWith("[Docker] ");
    const [name, bracket = ""] = option.label.replace("[Docker] ", "").split(" (");
    const key = modelKey(option);
    if (ui === "fi") return { name: NAMES_FI[name] ?? name, note: NOTES_FI[key] ?? bracket.replace(/\)$/, ""), docker };
    return { name, note: bracket.replace(/\)$/, ""), docker };
}

/** Name of the model in use for a category. */
export function modelName(data: ModelOptionsResponse, category: string, ui: UiLanguage): string {
    const current = data.current[category];
    const option = data.options[category]?.find((o) => modelKey(o) === modelKey(current));
    // Set in config.yaml to something outside the list: show the last part of the name or path
    return option ? describeModel(option, ui).name : (current.model.split(/[\\/]/).filter(Boolean).pop() ?? current.engine);
}
