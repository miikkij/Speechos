"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { MicIcon, StopIcon, UploadIcon } from "@/components/Icons";
import { LanguageSelect } from "@/components/LanguageSelect";
import { Eyebrow, buttonPrimary, buttonSecondary, fieldClass } from "@/components/ui";
import { useAudioDevices } from "@/hooks/useAudioDevices";
import { useLevels, useRecorder } from "@/hooks/useRecorder";
import { useStoredFlag } from "@/hooks/useStoredFlag";
import { getRecordings, type RecordingListItem } from "@/lib/api";
import { errorText } from "@/lib/errors";
import { downloadBlob, formatDate, formatTime, recordingName } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { recorder } from "@/lib/recorder";
import { NO_WORK, useApp } from "@/lib/store";

function LevelMeter({ active }: { active: boolean }) {
    const levels = useLevels();
    return (
        <div aria-hidden="true" className="flex h-10 w-full max-w-[520px] items-center gap-[3px]">
            {levels.map((level, i) => (
                <span
                    key={i}
                    className={`flex-1 rounded-sm ${active ? "bg-accent" : "bg-line-2"}`}
                    style={{ height: `${Math.round(4 + Math.min(1, level * 2.2) * 32)}px` }}
                />
            ))}
        </div>
    );
}

function LiveText() {
    const { t } = useI18n();
    const { live } = useRecorder();
    const box = useRef<HTMLDivElement>(null);
    const { status, committed, partial, message } = live;

    useEffect(() => {
        box.current?.scrollTo({ top: box.current.scrollHeight });
    }, [committed, partial]);

    if (status === "off") return null;
    return (
        <section aria-label={t("live.title")} className="flex w-full max-w-[640px] flex-col gap-2">
            <div
                ref={box}
                tabIndex={0}
                className="max-h-56 min-h-24 overflow-y-auto rounded-xl border border-line bg-bg px-4 py-3 text-base leading-relaxed"
            >
                {committed}
                <span className="text-muted">{partial}</span>
                {!committed && !partial && (
                    <span className="text-muted">{t(status === "connecting" ? "live.loading" : "live.listening")}</span>
                )}
            </div>
            <p className="m-0 text-xs text-muted">{status === "error" ? `${t("live.error")} ${message}` : t("live.note")}</p>
        </section>
    );
}

function UploadQueue() {
    const { t } = useI18n();
    const { uploads, work, clearUploads } = useApp();
    if (uploads.length === 0) return null;
    const finished = uploads.some((u) => u.status === "done" || u.status === "error");
    return (
        <section aria-label={t("upload.queue")} className="flex flex-col gap-2.5">
            <div className="flex items-baseline justify-between gap-3">
                <Eyebrow>{t("upload.queue")}</Eyebrow>
                {finished && (
                    <button type="button" onClick={clearUploads} className="cursor-pointer text-[13px] text-accent hover:text-accent-hover">
                        {t("upload.clear")}
                    </button>
                )}
            </div>
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0" aria-live="polite">
                {uploads.map((u) => {
                    const job = (u.recordingId && work[u.recordingId]) || NO_WORK;
                    const incomplete = u.status === "done" && (job.transcribeError || job.analyzeError);
                    const status = incomplete ? t("upload.incomplete") : t(`upload.${u.status}`);
                    return (
                        <li key={u.key} className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-[10px] border border-line bg-surface px-3.5 py-2.5">
                            <span className="min-w-0 flex-[1_1_200px] truncate font-medium">
                                {u.recordingId ? <Link href={`/analyze?r=${encodeURIComponent(u.recordingId)}`}>{u.name}</Link> : u.name}
                            </span>
                            <span className={`text-[13px] ${u.status === "error" || incomplete ? "text-bad" : u.status === "done" ? "text-ok" : "text-muted"}`}>
                                {status}
                                {u.status === "error" && ` ${errorText(u.error, t)}`}
                            </span>
                        </li>
                    );
                })}
            </ul>
        </section>
    );
}

export default function CapturePage() {
    const { t } = useI18n();
    const { language, setLanguage, options, setOption, recordingsVersion, system, finishRecording, addFiles } = useApp();
    const { status, duration, error } = useRecorder();
    const recording = status === "recording";
    // Microphone names become available after the first permission, which "recording" implies
    const devices = useAudioDevices(recording);
    const [deviceId, setDeviceId] = useState("");
    const chosenDevice = devices.some((d) => d.deviceId === deviceId) ? deviceId : "";
    // Transcribing over and over is heavy for a CPU, so it is on by default only with a GPU
    const [live, setLive] = useStoredFlag("live", system?.hardware.gpu_available ?? false);
    const [dragging, setDragging] = useState(false);
    const [recent, setRecent] = useState<{ items: RecordingListItem[]; error: unknown }>({ items: [], error: null });
    const [reload, setReload] = useState(0);
    const fileInput = useRef<HTMLInputElement>(null);

    useEffect(() => {
        getRecordings()
            .then((items) => setRecent({ items: items.slice(0, 3), error: null }))
            .catch((err: unknown) => setRecent({ items: [], error: err }));
    }, [recordingsVersion, reload]);

    const busy = status === "starting" || status === "saving";
    const hint = {
        idle: t("recorder.hintIdle"),
        starting: t("recorder.hintStarting"),
        recording: t("recorder.hintRecording"),
        saving: t("recorder.hintSaving"),
        unsaved: t("recorder.hintUnsaved"),
    }[status];

    const discard = () => {
        if (window.confirm(t("recorder.discardConfirm"))) recorder.reset();
    };

    const downloadUnsaved = () => {
        const blob = recorder.unsavedAudio();
        if (blob) downloadBlob(`speechos.${blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm"}`, blob);
    };

    return (
        <main className="mx-auto flex max-w-[980px] flex-col gap-6 px-4 py-8 sm:px-6 sm:py-10">
            <div>
                <h1 className="m-0 text-[26px] font-semibold tracking-tight">{t("capture.title")}</h1>
                <p className="mt-1.5 mb-0 text-[15px] text-muted">{t("capture.intro")}</p>
            </div>

            <section
                aria-label={t("capture.record")}
                className="flex flex-col items-center gap-5 rounded-2xl border border-line bg-surface px-4 py-8 sm:px-6"
            >
                {status !== "unsaved" && (
                    <button
                        type="button"
                        onClick={() => void (recording ? finishRecording() : recorder.start({ deviceId: chosenDevice, language, live }))}
                        disabled={busy}
                        aria-label={t(recording ? "recorder.stopLabel" : "recorder.startLabel")}
                        className={`flex h-24 w-24 cursor-pointer items-center justify-center rounded-full border-[6px] text-bg disabled:cursor-default disabled:opacity-60 ${
                            recording ? "border-[#3a1e1a] bg-rec" : "border-nav bg-fg hover:bg-white"
                        }`}
                    >
                        {recording ? <StopIcon /> : <MicIcon />}
                    </button>
                )}
                <div className="flex flex-col items-center gap-1 text-center">
                    <span className="font-mono text-[28px] font-medium tracking-wide" aria-live="off">
                        {formatTime(duration).padStart(5, "0")}
                    </span>
                    <span className="text-[13px] text-muted" aria-live="polite">
                        {hint}
                    </span>
                </div>

                {status === "unsaved" && (
                    <div className="flex flex-wrap justify-center gap-2.5">
                        <button type="button" onClick={() => void finishRecording()} className={buttonPrimary}>
                            {t("recorder.saveAgain")}
                        </button>
                        <button type="button" onClick={downloadUnsaved} className={buttonSecondary}>
                            {t("recorder.download")}
                        </button>
                        <button type="button" onClick={discard} className={buttonSecondary}>
                            {t("recorder.discard")}
                        </button>
                    </div>
                )}
                {status !== "unsaved" && <LevelMeter active={recording} />}
                {recording && (
                    <button type="button" onClick={discard} className="cursor-pointer text-[13px] text-muted underline underline-offset-2 hover:text-fg">
                        {t("recorder.discard")}
                    </button>
                )}
                {error && (
                    <p role="alert" className="m-0 max-w-[520px] text-center text-sm text-bad">
                        {t(`recorder.error.${error}`)}
                    </p>
                )}
                <LiveText />

                <div className="grid w-full max-w-[640px] gap-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))" }}>
                    <label className="flex flex-col gap-1.5 text-xs text-muted">
                        {t("capture.microphone")}
                        <select
                            value={chosenDevice}
                            onChange={(e) => setDeviceId(e.target.value)}
                            disabled={status !== "idle"}
                            className={`${fieldClass} p-2.5 text-sm`}
                        >
                            <option value="">{t("capture.defaultMicrophone")}</option>
                            {devices
                                .filter((d) => d.deviceId !== "default")
                                .map((d) => (
                                    <option key={d.deviceId} value={d.deviceId}>
                                        {d.label}
                                    </option>
                                ))}
                        </select>
                    </label>
                    <LanguageSelect
                        value={language}
                        onChange={setLanguage}
                        label={t("language.spoken")}
                        disabled={recording && live}
                        stacked
                    />
                </div>

                <fieldset className="m-0 flex w-full max-w-[640px] flex-wrap gap-x-6 gap-y-2.5 rounded-xl border border-line px-4 py-3.5">
                    <legend className="px-1.5 text-xs text-muted">{t("capture.options")}</legend>
                    {(
                        [
                            ["capture.optionLive", live, setLive, status !== "idle"],
                            ["capture.optionTranscript", options.transcript, (on: boolean) => setOption("transcript", on), false],
                            ["capture.optionVoice", options.voice, (on: boolean) => setOption("voice", on), false],
                        ] as const
                    ).map(([label, checked, set, disabled]) => (
                        <label key={label} className="flex min-h-8 items-center gap-2">
                            <input
                                type="checkbox"
                                checked={checked}
                                disabled={disabled}
                                onChange={(e) => set(e.target.checked)}
                                className="h-[18px] w-[18px] flex-none accent-accent"
                            />
                            {t(label)}
                        </label>
                    ))}
                </fieldset>
            </section>

            <section
                aria-label={t("upload.title")}
                onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    addFiles([...e.dataTransfer.files]);
                }}
                className={`flex flex-wrap items-center justify-center gap-4 rounded-2xl border-[1.5px] border-dashed px-6 py-7 text-center ${
                    dragging ? "border-accent bg-selected" : "border-line-3"
                }`}
            >
                <UploadIcon className="text-muted" />
                <div className="flex flex-col gap-0.5">
                    <span className="text-[15px] font-medium">{t("upload.drop")}</span>
                    <span className="text-[13px] text-muted">{t("upload.formats")}</span>
                </div>
                <button type="button" onClick={() => fileInput.current?.click()} className={`${buttonSecondary} min-h-11 cursor-pointer px-4`}>
                    {t("upload.choose")}
                </button>
                <input
                    ref={fileInput}
                    type="file"
                    multiple
                    accept="audio/*,.wav,.mp3,.flac,.ogg,.opus,.m4a,.webm"
                    aria-label={t("upload.choose")}
                    className="hidden"
                    onChange={(e) => {
                        addFiles([...(e.target.files ?? [])]);
                        e.target.value = ""; // choosing the same file again must work
                    }}
                />
            </section>

            <UploadQueue />

            {recent.error !== null && (
                <ErrorNote title="error.list" error={recent.error} onRetry={() => setReload((n) => n + 1)} />
            )}
            {recent.items.length > 0 && (
                <section aria-label={t("capture.recent")} className="flex flex-col gap-2.5">
                    <div className="flex items-baseline justify-between">
                        <Eyebrow>{t("capture.recent")}</Eyebrow>
                        <Link href="/analyze" className="text-[13px]">
                            {t("capture.all")}
                        </Link>
                    </div>
                    <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))" }}>
                        {recent.items.map((r) => (
                            <Link
                                key={r.id}
                                href={`/analyze?r=${encodeURIComponent(r.id)}`}
                                className="flex min-w-0 flex-col gap-1 rounded-xl border border-line bg-surface p-3.5 text-fg no-underline hover:border-line-3 hover:text-fg"
                            >
                                <span className="truncate font-medium">{recordingName(r, t)}</span>
                                <span className="font-mono text-xs text-muted">
                                    {formatDate(r.created_at)} · {formatTime(r.duration)}
                                </span>
                                <span className="truncate text-[13px] text-muted">
                                    {r.snippet || t(r.has_transcript ? "recording.noSpeech" : "recording.noTranscript")}
                                </span>
                            </Link>
                        ))}
                    </div>
                </section>
            )}
        </main>
    );
}
