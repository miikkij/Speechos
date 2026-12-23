const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:36300";

/** Language sent to the API. "auto" lets STT detect it and TTS use the configured voice. */
export type Language = "auto" | "fi" | "en";

export const LANGUAGES: Language[] = ["fi", "en", "auto"];

/** File name with an extension that matches the blob's real container. */
function audioFileName(file: Blob): string {
    if (file instanceof File && file.name) return file.name;
    const type = file.type.toLowerCase();
    if (type.includes("webm")) return "recording.webm";
    if (type.includes("ogg")) return "recording.ogg";
    if (type.includes("mp4") || type.includes("aac")) return "recording.m4a";
    if (type.includes("mpeg")) return "recording.mp3";
    if (type.includes("flac")) return "recording.flac";
    return "recording.wav";
}

export interface TranscriptionResult {
    /** What the user asked for; the detected language is in `language`. */
    requested_language?: string;
    text: string;
    segments: { start: number; end: number; text: string }[];
    language: string;
    language_probability: number;
    duration: number;
    processing_time: number;
}

export interface Recording {
    id: string;
    filename: string;
    /** Name given by the user or taken from the uploaded file; null for unnamed microphone recordings. */
    title: string | null;
    size_bytes: number;
    duration: number;
    created_at: string;
    language: string | null;
    has_transcript: boolean;
    has_analysis: boolean;
}

export interface RecordingListItem extends Recording {
    /** Start of the transcript, or the part around a search hit. */
    snippet: string;
}

export interface TranscriptLine {
    start: number;
    end: number;
    text: string;
    /** Raw speaker label from the voice analysis, if known. */
    speaker: string | null;
}

/** A recording with everything saved for it. */
export interface RecordingDetail extends Recording {
    transcription: TranscriptionResult | null;
    analysis: AnalysisResult | null;
    speaker_names: Record<string, string>;
    lines: TranscriptLine[] | null;
    lines_edited: boolean;
}

export interface RecordingPatch {
    title?: string;
    speaker_names?: Record<string, string>;
    /** null restores the original transcript. */
    lines?: TranscriptLine[] | null;
}

export interface ModelOption {
    engine: string;
    model: string;
    label: string;
    installed?: boolean;
    /** false: the model is downloaded when it is first used. null: not known. */
    downloaded?: boolean | null;
    /** Voices inside one model (Supertonic). */
    voices?: string[];
}

export interface ModelSelection {
    engine: string;
    model: string;
}

export interface ModelOptionsResponse {
    options: Record<string, ModelOption[]>;
    current: Record<string, ModelSelection>;
    gpu_available: boolean;
}

export interface SystemInfo {
    hardware: {
        mode: string;
        tier: string;
        cpu_cores: number;
        ram_gb: number;
        gpu_available: boolean;
        gpu_name: string | null;
        vram_gb: number;
    };
    models: {
        configured: Record<string, { engine: string; model: string; device: string }>;
        loaded: string[];
    };
}

export interface EmotionScore {
    label: string;
    score: number;
}

export interface AudioFeatures {
    duration: number;
    pitch: {
        mean_hz: number | null;
        min_hz: number | null;
        max_hz: number | null;
        std_hz: number | null;
    };
    energy: {
        mean_db: number;
        max_db: number;
        dynamic_range_db: number;
    };
    tempo_bpm: number;
    spectral: {
        centroid_mean_hz: number;
        rolloff_mean_hz: number;
        zero_crossing_rate: number;
    };
    speaking_rate: {
        syllables_per_sec: number;
        estimated_wpm: number;
    };
    mfcc_means: number[];
}

export interface DiarizationSegment {
    speaker: string;
    start: number;
    end: number;
    duration: number;
}

export interface DiarizationResult {
    segments: DiarizationSegment[];
    summary: {
        num_speakers: number;
        speakers: Record<string, number>;
    };
    error?: string;
}

export interface SpeechActivity {
    segments: { start: number; end: number }[];
    speech_seconds: number;
    speech_ratio: number;
}

export interface AnalysisResult {
    features: AudioFeatures;
    emotions: EmotionScore[];
    primary_emotion?: string;
    emotion_error?: string;
    emotion_available: boolean;
    diarization: DiarizationResult;
    diarization_available: boolean;
    speech?: SpeechActivity | null;
    vad_available?: boolean;
    processing_time: number;
}

export class ApiError extends Error {
    constructor(
        readonly status: number,
        /** The server's explanation, or an empty string. */
        readonly detail: string,
    ) {
        super(detail || `HTTP ${status}`);
    }
}

/** FastAPI answers {"detail": "text"} or, for invalid input, {"detail": [{"msg": "text"}]}. */
function errorDetail(body: string): string {
    try {
        const detail: unknown = (JSON.parse(body) as { detail?: unknown }).detail;
        if (typeof detail === "string") return detail;
        if (Array.isArray(detail)) return detail.map((d: { msg?: string }) => d.msg ?? "").join(" ").trim();
    } catch {
        // not JSON, e.g. an error page from a proxy
    }
    return "";
}

/** Throws ApiError when the server refuses, TypeError when it cannot be reached. */
async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
    const res = await fetch(`${API_BASE}${path}`, init);
    if (!res.ok) throw new ApiError(res.status, errorDetail(await res.text().catch(() => "")));
    return res;
}

export interface SynthesizeOptions {
    language?: Language;
    speed?: number;
    voice?: string;
}

export async function synthesize(text: string, options: SynthesizeOptions = {}): Promise<Blob> {
    const body: { text: string; language?: string; speed?: number; voice?: string } = { text };
    if (options.language && options.language !== "auto") body.language = options.language;
    if (options.speed !== undefined) body.speed = options.speed;
    if (options.voice) body.voice = options.voice;
    const res = await apiFetch("/api/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    return res.blob();
}

const recordingPath = (id: string) => `/api/recordings/${encodeURIComponent(id)}`;

/** Newest first. `query` searches names and saved transcripts. */
export async function getRecordings(query = ""): Promise<RecordingListItem[]> {
    const res = await apiFetch(`/api/recordings${query ? `?q=${encodeURIComponent(query)}` : ""}`);
    const data = await res.json();
    return data.recordings;
}

export async function getRecording(id: string): Promise<RecordingDetail> {
    return (await apiFetch(recordingPath(id))).json();
}

export async function uploadRecording(file: Blob, source: "microphone" | "upload"): Promise<RecordingDetail> {
    const form = new FormData();
    form.append("file", file, audioFileName(file));
    form.append("source", source);
    return (await apiFetch("/api/recordings", { method: "POST", body: form })).json();
}

export async function updateRecording(id: string, patch: RecordingPatch): Promise<RecordingDetail> {
    const res = await apiFetch(recordingPath(id), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
    });
    return res.json();
}

/** Transcribes on the server and saves the result there. Replaces earlier edits. */
export async function transcribeRecording(id: string, language: Language): Promise<RecordingDetail> {
    const form = new FormData();
    form.append("language", language);
    return (await apiFetch(`${recordingPath(id)}/transcribe`, { method: "POST", body: form })).json();
}

export async function analyzeRecording(id: string): Promise<RecordingDetail> {
    return (await apiFetch(`${recordingPath(id)}/analyze`, { method: "POST" })).json();
}

export async function deleteRecording(id: string): Promise<void> {
    await apiFetch(recordingPath(id), { method: "DELETE" });
}

export async function getRecordingBlob(id: string): Promise<Blob> {
    return (await apiFetch(`${recordingPath(id)}/audio`)).blob();
}

export function liveTranscriptionUrl(language: Language): string {
    return `${API_BASE.replace(/^http/, "ws")}/ws/transcribe?language=${language}`;
}

export async function getSystemInfo(): Promise<SystemInfo> {
    const res = await apiFetch("/api/system/info");
    return res.json();
}

export async function getModelOptions(): Promise<ModelOptionsResponse> {
    const res = await apiFetch("/api/system/model-options");
    return res.json();
}

export async function switchModel(category: string, engine: string, model: string): Promise<void> {
    await apiFetch("/api/system/switch-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category, engine, model }),
    });
}

export async function checkHealth(): Promise<boolean> {
    try {
        await apiFetch("/health");
        return true;
    } catch {
        return false;
    }
}
