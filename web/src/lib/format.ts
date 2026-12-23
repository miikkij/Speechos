import type { Recording, TranscriptLine } from "@/lib/api";
import type { Translate } from "@/lib/i18n";
import type { TextKey } from "@/lib/texts";

/** 83.4 → "1:23", 3723 → "1:02:03" */
export function formatTime(seconds: number): string {
    const s = Math.max(0, Math.floor(seconds));
    const p = (n: number) => String(n).padStart(2, "0");
    const hours = Math.floor(s / 3600);
    const minutes = Math.floor((s % 3600) / 60);
    return hours ? `${hours}:${p(minutes)}:${p(s % 60)}` : `${minutes}:${p(s % 60)}`;
}

/** 83.456 → "00:01:23,456" (SRT) */
function srtTime(seconds: number): string {
    const ms = Math.max(0, Math.round(seconds * 1000));
    const h = Math.floor(ms / 3_600_000);
    const m = Math.floor((ms % 3_600_000) / 60_000);
    const s = Math.floor((ms % 60_000) / 1000);
    const rest = ms % 1000;
    const p = (n: number, w = 2) => String(n).padStart(w, "0");
    return `${p(h)}:${p(m)}:${p(s)},${p(rest, 3)}`;
}

export function formatDate(iso: string): string {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return `${d.getDate()}.${d.getMonth() + 1}.`;
}

/** The given name, or "Recording 23.12. 14.05" for unnamed microphone recordings. */
export function recordingName(rec: Pick<Recording, "title" | "created_at" | "id">, t: Translate): string {
    if (rec.title) return rec.title;
    const d = new Date(rec.created_at);
    if (Number.isNaN(d.getTime())) return rec.id;
    const time = `${d.getHours()}.${String(d.getMinutes()).padStart(2, "0")}`;
    return t("recording.unnamed", { date: formatDate(rec.created_at), time });
}

const EMOTIONS: Record<string, TextKey> = {
    angry: "emotion.angry", ang: "emotion.angry", anger: "emotion.angry",
    disgusted: "emotion.disgusted", disgust: "emotion.disgusted",
    fearful: "emotion.fearful", fear: "emotion.fearful",
    happy: "emotion.happy", hap: "emotion.happy", happiness: "emotion.happy",
    neutral: "emotion.neutral", neu: "emotion.neutral",
    sad: "emotion.sad", sadness: "emotion.sad",
    surprised: "emotion.surprised", surprise: "emotion.surprised",
    calm: "emotion.calm",
    other: "emotion.other", unk: "emotion.other", unknown: "emotion.other",
};

/** "生气/angry" or "ANGRY" → "Angry" / "Vihainen" */
export function emotionLabel(raw: string, t: Translate): string {
    const part = raw.includes("/") ? raw.split("/").pop() ?? raw : raw;
    const clean = part.replace(/[^a-zA-Z ]/g, "").trim().toLowerCase();
    const key = EMOTIONS[clean];
    if (key) return t(key);
    return clean ? clean.charAt(0).toUpperCase() + clean.slice(1) : raw;
}

const SPEAKER_COLORS = ["#8ab4ff", "#e8954a", "#b9e07a", "#c9a7ff", "#7fd1c7", "#f2b84b", "#f59ac0", "#b8c0cc"];

export interface SpeakerInfo {
    name: string;
    /** Fits a narrow lane: "P1", or the given name. */
    short: string;
    color: string;
}

export type Speakers = Map<string, SpeakerInfo>;

/** Names and colors for raw speaker labels (SPEAKER_0 …). `names` holds the ones the user has given. */
export function speakerPalette(rawLabels: string[], names: Record<string, string>, t: Translate): Speakers {
    const sorted = [...new Set(rawLabels)].sort();
    return new Map(
        sorted.map((raw, i) => [
            raw,
            {
                name: names[raw] || t("speaker.default", { n: i + 1 }),
                short: names[raw] || t("speaker.short", { n: i + 1 }),
                color: SPEAKER_COLORS[i % SPEAKER_COLORS.length],
            },
        ]),
    );
}

export function toPlainText(lines: TranscriptLine[], names: Speakers): string {
    return lines
        .map((l) => {
            const who = l.speaker ? names.get(l.speaker)?.name : null;
            return `[${formatTime(l.start)}]${who ? ` ${who}:` : ""} ${l.text}`;
        })
        .join("\n");
}

export function toSrt(lines: TranscriptLine[], names: Speakers): string {
    return lines
        .map((l, i) => {
            const who = l.speaker ? names.get(l.speaker)?.name : null;
            return `${i + 1}\n${srtTime(l.start)} --> ${srtTime(l.end)}\n${who ? `${who}: ` : ""}${l.text}\n`;
        })
        .join("\n");
}

export function downloadBlob(filename: string, blob: Blob): void {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

/** Leaves out characters that Windows does not allow in file names. */
export function safeFileName(name: string): string {
    return name.replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_").replace(/[. ]+$/, "") || "speechos";
}

/** Sample rate from a WAV (RIFF) header, or null for other formats. */
export async function wavSampleRate(blob: Blob): Promise<number | null> {
    const view = new DataView(await blob.slice(0, 28).arrayBuffer());
    if (view.byteLength < 28 || view.getUint32(0, false) !== 0x52494646) return null; // "RIFF"
    return view.getUint32(24, true);
}
