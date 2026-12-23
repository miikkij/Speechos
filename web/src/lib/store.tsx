"use client";

import { useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useLanguage } from "@/hooks/useLanguage";
import { useStoredFlag } from "@/hooks/useStoredFlag";
import {
    analyzeRecording,
    checkHealth,
    deleteRecording,
    getRecording,
    getSystemInfo,
    transcribeRecording,
    updateRecording,
    uploadRecording,
    type Language,
    type RecordingDetail,
    type RecordingPatch,
    type SystemInfo,
} from "@/lib/api";
import { recorder } from "@/lib/recorder";

export interface AnalysisOptions {
    transcript: boolean;
    voice: boolean;
}

/** What is going on with one recording. Errors are kept as thrown; errorText() turns them into words. */
export interface RecordingWork {
    loadError: unknown;
    transcribing: boolean;
    transcribeError: unknown;
    analyzing: boolean;
    analyzeError: unknown;
    /** Text seen while speaking, shown until the full transcript is ready. */
    preview: string;
}

export type UploadStatus = "waiting" | "uploading" | "processing" | "done" | "error";

export interface UploadItem {
    key: number;
    name: string;
    status: UploadStatus;
    recordingId: string | null;
    error: unknown;
}

export interface SynthesisClip {
    id: number;
    text: string;
    voice: string;
    blob: Blob;
}

interface AppState {
    /** null until the first check has finished. */
    online: boolean | null;
    system: SystemInfo | null;

    /** Spoken language for transcription and speech synthesis. */
    language: Language;
    setLanguage: (lang: Language) => void;
    options: AnalysisOptions;
    setOption: (name: keyof AnalysisOptions, on: boolean) => void;

    /** Bumped whenever something shown in the list of recordings changes. */
    recordingsVersion: number;
    details: Record<string, RecordingDetail>;
    work: Record<string, RecordingWork>;
    /** Loads a recording. One with no results yet is analyzed right away. */
    openRecording: (id: string) => void;
    transcribe: (id: string, language?: Language) => Promise<void>;
    analyzeVoice: (id: string) => Promise<void>;
    /** Rejects when the change could not be saved. */
    saveChanges: (id: string, patch: RecordingPatch) => Promise<void>;
    removeRecording: (id: string) => Promise<void>;

    /** Stops the microphone, saves the recording and opens it. Also retries after a failed save. */
    finishRecording: () => Promise<void>;
    uploads: UploadItem[];
    addFiles: (files: File[]) => void;
    clearUploads: () => void;

    clips: SynthesisClip[];
    addClip: (clip: Omit<SynthesisClip, "id">) => void;
}

const AppContext = createContext<AppState | null>(null);

export const NO_WORK: RecordingWork = {
    loadError: null,
    transcribing: false,
    transcribeError: null,
    analyzing: false,
    analyzeError: null,
    preview: "",
};

const HEALTH_INTERVAL_MS = 10_000;

function useSystem(): { online: boolean | null; system: SystemInfo | null } {
    const [online, setOnline] = useState<boolean | null>(null);
    const [system, setSystem] = useState<SystemInfo | null>(null);
    useEffect(() => {
        let alive = true;
        const poll = async () => {
            const ok = await checkHealth();
            if (!alive) return;
            setOnline(ok);
            if (!ok) return;
            const next = await getSystemInfo().catch(() => null);
            // Keep the old object when nothing changed, so the whole app does not render every ten seconds
            if (alive && next) setSystem((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next));
        };
        void poll();
        const id = setInterval(poll, HEALTH_INTERVAL_MS);
        return () => {
            alive = false;
            clearInterval(id);
        };
    }, []);
    return { online, system };
}

export function AppProvider({ children }: { children: React.ReactNode }) {
    const router = useRouter();
    const { online, system } = useSystem();
    const [language, setLanguage] = useLanguage();
    const [wantTranscript, setWantTranscript] = useStoredFlag("run.transcript", true);
    const [wantVoice, setWantVoice] = useStoredFlag("run.voice", true);
    const [recordingsVersion, setRecordingsVersion] = useState(0);
    const [details, setDetails] = useState<Record<string, RecordingDetail>>({});
    const [work, setWork] = useState<Record<string, RecordingWork>>({});
    const [uploads, setUploads] = useState<UploadItem[]>([]);
    const [clips, setClips] = useState<SynthesisClip[]>([]);

    // Long-running jobs read the settings when they start, not when they were queued
    const settings = useRef({ language, wantTranscript, wantVoice });
    useEffect(() => {
        settings.current = { language, wantTranscript, wantVoice };
    }, [language, wantTranscript, wantVoice]);

    const running = useRef(new Set<string>());
    const queue = useRef<{ key: number; file: File }[]>([]);
    const queueBusy = useRef(false);
    const nextKey = useRef(0);

    const bump = useCallback(() => setRecordingsVersion((n) => n + 1), []);

    const patchWork = useCallback((id: string, update: Partial<RecordingWork>) => {
        setWork((prev) => ({ ...prev, [id]: { ...(prev[id] ?? NO_WORK), ...update } }));
    }, []);

    const store = useCallback((detail: RecordingDetail) => {
        setDetails((prev) => ({ ...prev, [detail.id]: detail }));
    }, []);

    /** Runs one kind of job per recording at a time. */
    const runJob = useCallback(
        async (
            id: string,
            kind: "transcrib" | "analyz",
            job: () => Promise<RecordingDetail>,
        ): Promise<void> => {
            const name = `${kind}:${id}`;
            if (running.current.has(name)) return;
            running.current.add(name);
            const [busy, failed] =
                kind === "transcrib"
                    ? (["transcribing", "transcribeError"] as const)
                    : (["analyzing", "analyzeError"] as const);
            patchWork(id, { [busy]: true, [failed]: null });
            try {
                await job();
                // The other job may have finished meanwhile: read the state that has both results
                store(await getRecording(id));
                patchWork(id, { [busy]: false, ...(kind === "transcrib" ? { preview: "" } : {}) });
                bump();
            } catch (err) {
                patchWork(id, { [busy]: false, [failed]: err });
            } finally {
                running.current.delete(name);
            }
        },
        [bump, patchWork, store],
    );

    const transcribe = useCallback(
        (id: string, lang?: Language) =>
            runJob(id, "transcrib", () => transcribeRecording(id, lang ?? settings.current.language)),
        [runJob],
    );
    const analyzeVoice = useCallback((id: string) => runJob(id, "analyz", () => analyzeRecording(id)), [runJob]);

    const runChosen = useCallback(
        (id: string) =>
            Promise.all([
                settings.current.wantTranscript ? transcribe(id) : undefined,
                settings.current.wantVoice ? analyzeVoice(id) : undefined,
            ]),
        [transcribe, analyzeVoice],
    );

    const openRecording = useCallback(
        (id: string) => {
            patchWork(id, { loadError: null });
            getRecording(id)
                .then((detail) => {
                    store(detail);
                    if (!detail.has_transcript && !detail.has_analysis) void runChosen(id);
                })
                .catch((err: unknown) => patchWork(id, { loadError: err }));
        },
        [patchWork, runChosen, store],
    );

    const saveChanges = useCallback(
        async (id: string, patch: RecordingPatch) => {
            store(await updateRecording(id, patch));
            bump();
        },
        [bump, store],
    );

    const removeRecording = useCallback(
        async (id: string) => {
            await deleteRecording(id);
            setDetails((prev) => Object.fromEntries(Object.entries(prev).filter(([key]) => key !== id)));
            bump();
        },
        [bump],
    );

    const finishRecording = useCallback(async () => {
        const preview = recorder.getState().live;
        const blob = recorder.unsavedAudio() ?? (await recorder.stop());
        if (!blob) return;
        recorder.markSaving();
        try {
            const detail = await uploadRecording(blob, "microphone");
            recorder.reset();
            store(detail);
            patchWork(detail.id, { preview: (preview.committed + preview.partial).trim() });
            bump();
            void runChosen(detail.id);
            router.push(`/analyze?r=${encodeURIComponent(detail.id)}`);
        } catch {
            recorder.markUnsaved(); // the audio stays in memory until it is saved or thrown away
        }
    }, [bump, patchWork, router, runChosen, store]);

    useEffect(() => {
        recorder.onInterrupted = () => void finishRecording();
        return () => {
            recorder.onInterrupted = null;
        };
    }, [finishRecording]);

    const patchUpload = useCallback((key: number, update: Partial<UploadItem>) => {
        setUploads((prev) => prev.map((u) => (u.key === key ? { ...u, ...update } : u)));
    }, []);

    /** One file at a time: the models handle one recording at a time anyway. */
    const drainQueue = useCallback(
        async (openWhenSaved: boolean) => {
            if (queueBusy.current) return;
            queueBusy.current = true;
            for (let next = queue.current.shift(); next; next = queue.current.shift()) {
                const { key, file } = next;
                patchUpload(key, { status: "uploading" });
                try {
                    const detail = await uploadRecording(file, "upload");
                    store(detail);
                    bump();
                    patchUpload(key, { status: "processing", recordingId: detail.id });
                    const done = runChosen(detail.id);
                    if (openWhenSaved) router.push(`/analyze?r=${encodeURIComponent(detail.id)}`);
                    await done;
                    patchUpload(key, { status: "done" });
                } catch (err) {
                    patchUpload(key, { status: "error", error: err });
                }
            }
            queueBusy.current = false;
        },
        [bump, patchUpload, router, runChosen, store],
    );

    const addFiles = useCallback(
        (files: File[]) => {
            if (!files.length) return;
            const alone = files.length === 1 && !queueBusy.current;
            const items = files.map((file) => ({ key: (nextKey.current += 1), file }));
            queue.current.push(...items);
            setUploads((prev) => [
                ...prev,
                ...items.map(({ key, file }): UploadItem => ({
                    key,
                    name: file.name,
                    status: "waiting",
                    recordingId: null,
                    error: null,
                })),
            ]);
            void drainQueue(alone);
        },
        [drainQueue],
    );

    const clearUploads = useCallback(
        () => setUploads((prev) => prev.filter((u) => u.status !== "done" && u.status !== "error")),
        [],
    );

    const addClip = useCallback((clip: Omit<SynthesisClip, "id">) => {
        const id = (nextKey.current += 1);
        setClips((prev) => [{ ...clip, id }, ...prev].slice(0, 10));
    }, []);

    // Warn before the page closes with audio that exists only in this tab
    const uploading = uploads.some((u) => u.status === "waiting" || u.status === "uploading");
    useEffect(() => {
        const warn = (e: BeforeUnloadEvent) => {
            if (recorder.getState().status !== "idle" || uploading) e.preventDefault();
        };
        window.addEventListener("beforeunload", warn);
        return () => window.removeEventListener("beforeunload", warn);
    }, [uploading]);

    const value = useMemo<AppState>(
        () => ({
            online,
            system,
            language,
            setLanguage,
            options: { transcript: wantTranscript, voice: wantVoice },
            setOption: (name, on) => (name === "transcript" ? setWantTranscript(on) : setWantVoice(on)),
            recordingsVersion,
            details,
            work,
            openRecording,
            transcribe,
            analyzeVoice,
            saveChanges,
            removeRecording,
            finishRecording,
            uploads,
            addFiles,
            clearUploads,
            clips,
            addClip,
        }),
        [
            online, system, language, setLanguage, wantTranscript, wantVoice, setWantTranscript, setWantVoice,
            recordingsVersion, details, work, openRecording, transcribe, analyzeVoice, saveChanges, removeRecording,
            finishRecording, uploads, addFiles, clearUploads, clips, addClip,
        ],
    );

    return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
    const ctx = useContext(AppContext);
    if (!ctx) throw new Error("useApp must be used inside <AppProvider>");
    return ctx;
}

