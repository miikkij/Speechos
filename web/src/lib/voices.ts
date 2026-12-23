import type { ModelOption } from "@/lib/api";
import type { Translate, UiLanguage } from "@/lib/i18n";
import { describeModel, modelKey } from "@/lib/models";
import type { TextKey } from "@/lib/texts";

export interface Voice {
    key: string;
    engine: string;
    model: string;
    name: string;
    /** ISO 639-1 codes; "multi" = verified to speak Finnish and English; "other" = not verified. */
    languages: string[];
    tags: string[];
    note: string;
    installed: boolean;
    /** true: choosing it starts a download the first time it speaks. */
    downloads: boolean;
    /** Voices inside this model, e.g. F1–F5 and M1–M5. */
    variants: string[];
    /** The engine cannot change its speaking speed. */
    fixedSpeed: boolean;
}

interface Meta {
    name: string;
    languages: string[];
    tags: TextKey[];
    note: TextKey;
}

// Notes on Finnish voices come from api/bench (round-trip character error rate over 3 seeds)
const KNOWN: Record<string, Meta> = {
    "piper|fi_FI-harri-medium": { name: "Harri", languages: ["fi"], tags: ["tag.fast"], note: "voice.note.harri" },
    "piper|fi_FI-harri-low": { name: "Harri (light)", languages: ["fi"], tags: ["tag.small"], note: "voice.note.harriLow" },
    "supertonic|supertonic-3": {
        name: "Supertonic 3",
        languages: ["multi"],
        tags: ["tag.natural", "tag.manyVoices"],
        note: "voice.note.supertonic",
    },
    "chatterbox-fi|sample": {
        name: "Chatterbox-Finnish",
        languages: ["fi"],
        tags: ["tag.natural", "tag.gpu"],
        note: "voice.note.chatterboxFi",
    },
    "chatterbox|multilingual": {
        name: "Chatterbox Multilingual",
        languages: ["multi"],
        tags: ["tag.expressive", "tag.gpu"],
        note: "voice.note.chatterboxMulti",
    },
    "espeak|fi": { name: "eSpeak", languages: ["fi"], tags: ["tag.small"], note: "voice.note.espeak" },
    "espeak|en": { name: "eSpeak", languages: ["en"], tags: ["tag.small"], note: "voice.note.espeak" },
    "kokoro|default": { name: "Kokoro", languages: ["en"], tags: ["tag.natural"], note: "voice.note.kokoro" },
    "piper|en_US-lessac-medium": { name: "Lessac", languages: ["en"], tags: ["tag.fast"], note: "voice.note.lessac" },
};

const ADJUSTABLE_SPEED = new Set(["piper", "supertonic", "kokoro", "melotts", "espeak"]);

/**
 * Only Finnish/English codes in the model name are trusted. A label like "17 langs" says nothing about
 * Finnish (XTTS-v2 has no Finnish), so other engines are listed under "all languages" only.
 */
function guessLanguages(opt: ModelOption): string[] {
    const m = opt.model.toLowerCase();
    if (m.startsWith("fi_") || m === "fi") return ["fi"];
    if (m.startsWith("en_") || m === "en" || m === "english") return ["en"];
    return ["other"];
}

/** Turns the API's TTS options into voice cards. */
export function toVoices(options: ModelOption[], ui: UiLanguage, t: Translate): Voice[] {
    return options.map((opt) => {
        const key = modelKey(opt);
        const meta = KNOWN[key];
        const { name, note, docker } = describeModel(opt, ui);
        return {
            key,
            engine: opt.engine,
            model: opt.model,
            name: meta?.name ?? name,
            languages: meta?.languages ?? guessLanguages(opt),
            tags: [...(docker ? ["Docker"] : []), ...(meta?.tags ?? []).map((tag) => t(tag))],
            note: meta ? t(meta.note) : note,
            installed: opt.installed !== false,
            downloads: opt.downloaded === false,
            variants: opt.voices ?? [],
            fixedSpeed: !ADJUSTABLE_SPEED.has(opt.engine),
        };
    });
}

export function speaksLanguage(voice: Voice, language: string): boolean {
    if (language === "auto") return true;
    return voice.languages.includes(language) || voice.languages.includes("multi");
}
