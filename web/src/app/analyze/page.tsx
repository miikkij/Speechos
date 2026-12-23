"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";
import { Insights } from "@/components/analyze/Insights";
import { RecordingsSidebar } from "@/components/analyze/RecordingsSidebar";
import { Transcript } from "@/components/analyze/Transcript";
import { ErrorNote } from "@/components/ErrorNote";
import { DownloadIcon, PauseIcon, PlayIcon, TrashIcon } from "@/components/Icons";
import { InlineEdit } from "@/components/InlineEdit";
import { Menu } from "@/components/Menu";
import { Panel, Skeleton, buttonSecondary, fieldClass } from "@/components/ui";
import { Waveform } from "@/components/Waveform";
import { useAudioElement } from "@/hooks/useAudioElement";
import { usePeaks } from "@/hooks/usePeaks";
import { getModelOptions, getRecordingBlob, type RecordingDetail } from "@/lib/api";
import { downloadBlob, formatTime, recordingName, safeFileName, speakerPalette, toPlainText, toSrt } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { modelName } from "@/lib/models";
import { NO_WORK, useApp } from "@/lib/store";

const BUCKETS = 140;
const RATES = [0.75, 1, 1.25, 1.5, 2];

interface LaneItem {
    start: number;
    end: number;
    /** Written on the bar when there is room. */
    text?: string;
    name: string;
    color: string;
}

function Lane({ items, duration }: { items: LaneItem[]; duration: number }) {
    return (
        <div className="relative h-[22px] overflow-hidden rounded-md bg-surface-2">
            {items.map((it, i) => (
                <span
                    key={i}
                    title={`${it.name} · ${formatTime(it.start)}–${formatTime(it.end)}`}
                    className="absolute top-0 bottom-0 flex items-center overflow-hidden border-r border-surface pl-1.5 text-[11px] font-semibold whitespace-nowrap text-bg"
                    style={{
                        left: `${(it.start / duration) * 100}%`,
                        width: `${((it.end - it.start) / duration) * 100}%`,
                        background: it.color,
                    }}
                >
                    {it.text}
                </span>
            ))}
        </div>
    );
}

/** The audio of a recording, loaded once per recording. */
function useRecordingAudio(id: string): { blob: Blob | null; error: unknown; retry: () => void } {
    const [state, setState] = useState<{ blob: Blob | null; error: unknown }>({ blob: null, error: null });
    const [attempt, setAttempt] = useState(0);
    useEffect(() => {
        let alive = true;
        getRecordingBlob(id)
            .then((blob) => alive && setState({ blob, error: null }))
            .catch((error: unknown) => alive && setState({ blob: null, error }));
        return () => {
            alive = false;
        };
    }, [id, attempt]);
    return { ...state, retry: () => setAttempt((n) => n + 1) };
}

/** "Whisper Large v3 · Finnish Whisper …": the models that a new analysis would use. */
function useModelsLine(refreshKey: unknown): string | null {
    const { ui } = useI18n();
    const [line, setLine] = useState<string | null>(null);
    useEffect(() => {
        getModelOptions()
            .then((data) => {
                const names = ["stt", "stt_fi", "emotion", "diarization"].map((category) => {
                    const current = data.current[category];
                    return current && current.engine !== "none" ? modelName(data, category, ui) : null;
                });
                setLine(names.filter(Boolean).join(" · ") || null);
            })
            .catch(() => setLine(null));
        // Read again after each analysis: the API may replace a model that cannot load
    }, [refreshKey, ui]);
    return line;
}

function RecordingView({ recording }: { recording: RecordingDetail }) {
    const router = useRouter();
    const { t, number } = useI18n();
    const { work: allWork, language, setLanguage, transcribe, analyzeVoice, saveChanges, removeRecording } = useApp();
    const { id, analysis, transcription, lines } = recording;
    const work = allWork[id] ?? NO_WORK;
    const [removeError, setRemoveError] = useState<unknown>(null);

    const file = useRecordingAudio(id);
    const peaks = usePeaks(file.blob, BUCKETS);
    const { attach: attachAudio, ...audio } = useAudioElement(file.blob);
    const modelsLine = useModelsLine(analysis?.processing_time);
    const duration = audio.duration || recording.duration;

    const speakers = useMemo(() => {
        const labels = [
            ...(analysis?.diarization.segments.map((s) => s.speaker) ?? []),
            ...(lines?.flatMap((l) => l.speaker ?? []) ?? []),
        ];
        return speakerPalette(labels, recording.speaker_names, t);
    }, [analysis, lines, recording.speaker_names, t]);

    const speakerItems = (analysis?.diarization.segments ?? []).map((s): LaneItem => {
        const speaker = speakers.get(s.speaker);
        return { ...s, text: speaker?.short, name: speaker?.name ?? s.speaker, color: speaker?.color ?? "#8b929c" };
    });
    const speech = analysis?.speech?.segments ?? [];
    const speechItems = speech.map((s): LaneItem => ({ ...s, name: t("player.speech"), color: "#3a4150" }));
    const speechMask =
        speech.length && duration
            ? Array.from({ length: BUCKETS }, (_, i) => {
                  const time = ((i + 0.5) / BUCKETS) * duration;
                  return speech.some((s) => time >= s.start - 0.15 && time <= s.end + 0.15);
              })
            : undefined;

    const name = recordingName(recording, t);
    const meta = [
        formatTime(duration),
        "16 kHz mono",
        transcription?.language.toUpperCase(),
        analysis && t("player.analyzedIn", { seconds: number(analysis.processing_time, 1) }),
    ]
        .filter(Boolean)
        .join(" · ");

    const saveText = (extension: string, content: string, type = "text/plain;charset=utf-8") =>
        downloadBlob(`${safeFileName(name)}.${extension}`, new Blob([content], { type }));

    const remove = async () => {
        if (!window.confirm(t("recording.deleteConfirm", { name }))) return;
        try {
            await removeRecording(id);
            router.push("/analyze");
        } catch (err) {
            setRemoveError(err);
        }
    };

    return (
        <>
            <main className="flex min-w-0 flex-[999_1_560px] flex-col gap-5">
                <Panel label={t("player.title")} className="gap-[18px] max-sm:p-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="min-w-0 flex-[1_1_260px]">
                            <InlineEdit
                                value={recording.title ?? ""}
                                placeholder={name}
                                label={t("recording.rename")}
                                maxLength={200}
                                onSave={(title) => saveChanges(id, { title })}
                            >
                                <h1 className="m-0 min-w-0 truncate text-xl font-semibold tracking-tight">{name}</h1>
                            </InlineEdit>
                            <p className="mt-1 mb-0 text-[13px] text-muted">{meta}</p>
                        </div>
                        <div className="flex flex-wrap gap-2">
                            <Menu
                                label={t("export.title")}
                                icon={<DownloadIcon />}
                                items={[
                                    {
                                        label: t("export.txt"),
                                        disabled: !lines,
                                        onSelect: () => saveText("txt", toPlainText(lines ?? [], speakers)),
                                    },
                                    {
                                        label: t("export.srt"),
                                        disabled: !lines,
                                        onSelect: () => saveText("srt", toSrt(lines ?? [], speakers)),
                                    },
                                    {
                                        label: t("export.json"),
                                        onSelect: () => saveText("json", JSON.stringify(recording, null, 2), "application/json"),
                                    },
                                    {
                                        label: t("export.wav"),
                                        disabled: !file.blob,
                                        onSelect: () => file.blob && downloadBlob(`${safeFileName(name)}.wav`, file.blob),
                                    },
                                ]}
                            />
                            <button
                                type="button"
                                onClick={() => void remove()}
                                aria-label={t("recording.delete")}
                                title={t("recording.delete")}
                                className={`${buttonSecondary} cursor-pointer`}
                            >
                                <TrashIcon />
                            </button>
                        </div>
                    </div>

                    {removeError !== null && <ErrorNote title="error.delete" error={removeError} onRetry={() => void remove()} />}
                    {file.error !== null && <ErrorNote title="error.audio" error={file.error} onRetry={file.retry} />}

                    <div className="flex items-center gap-3.5">
                        <button
                            type="button"
                            onClick={audio.toggle}
                            disabled={!audio.src}
                            aria-label={t(audio.playing ? "player.pause" : "player.play")}
                            className="flex h-11 w-11 flex-none cursor-pointer items-center justify-center rounded-full bg-accent text-bg hover:bg-accent-hover disabled:opacity-50"
                        >
                            {audio.playing ? <PauseIcon /> : <PlayIcon />}
                        </button>
                        <span className="font-mono text-[13px] text-muted">
                            <span className="text-fg">{formatTime(audio.currentTime)}</span> / {formatTime(duration)}
                        </span>
                        <label className="ml-auto flex items-center gap-1.5 text-xs text-muted">
                            {t("player.speed")}
                            <select
                                value={audio.rate}
                                onChange={(e) => audio.setRate(Number(e.target.value))}
                                className={`${fieldClass} px-2 py-1.5 text-xs`}
                            >
                                {RATES.map((r) => (
                                    <option key={r} value={r}>
                                        {number(r, r % 1 ? (r * 10) % 1 ? 2 : 1 : 0)}×
                                    </option>
                                ))}
                            </select>
                        </label>
                        <audio ref={attachAudio} src={audio.src} preload="metadata" {...audio.bind} />
                    </div>

                    {/* Waveform, lanes and time scale share one grid, so a point in time is at the same place in all */}
                    <div className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-2.5 gap-y-2 max-sm:grid-cols-1 max-sm:gap-y-1">
                        <span className="max-sm:hidden" />
                        <Waveform
                            values={peaks?.values ?? null}
                            duration={duration}
                            currentTime={audio.currentTime}
                            onSeek={(time) => audio.seek(time)}
                            speech={speechMask}
                        />
                        {duration > 0 && speakerItems.length > 0 && (
                            <>
                                <span className="text-xs text-muted">{t("player.speakers")}</span>
                                <Lane items={speakerItems} duration={duration} />
                            </>
                        )}
                        {duration > 0 && speechItems.length > 0 && (
                            <>
                                <span className="text-xs text-muted">{t("player.speech")}</span>
                                <Lane items={speechItems} duration={duration} />
                            </>
                        )}
                        <span className="max-sm:hidden" />
                        <div className="relative h-4 font-mono text-[11px] text-faint" aria-hidden="true">
                            {[0, 0.25, 0.5, 0.75].map((f) => (
                                <span key={f} className="absolute top-0" style={{ left: `${f * 100}%` }}>
                                    {formatTime(f * duration)}
                                </span>
                            ))}
                        </div>
                    </div>
                </Panel>

                <Transcript
                    recording={recording}
                    work={work}
                    currentTime={audio.currentTime}
                    speakers={speakers}
                    language={language}
                    onLanguage={setLanguage}
                    onSeek={(time) => audio.seek(time, true)}
                    onTranscribe={() => void transcribe(id)}
                    onSaveLines={(next) => saveChanges(id, { lines: next })}
                />
            </main>
            <Insights
                recording={recording}
                work={work}
                speakers={speakers}
                modelsLine={modelsLine}
                onAnalyze={() => void analyzeVoice(id)}
                onRenameSpeaker={(raw, speakerName) =>
                    saveChanges(id, { speaker_names: { ...recording.speaker_names, [raw]: speakerName } })
                }
            />
        </>
    );
}

function AnalyzeWorkspace() {
    const { t } = useI18n();
    const recordingId = useSearchParams().get("r");
    const { details, work, openRecording } = useApp();
    const recording = recordingId ? details[recordingId] : undefined;
    const loadError = recordingId ? work[recordingId]?.loadError ?? null : null;

    useEffect(() => {
        if (recordingId) openRecording(recordingId);
    }, [recordingId, openRecording]);

    return (
        <div className="mx-auto flex max-w-[1560px] flex-wrap items-start gap-5 p-4 sm:p-6">
            <RecordingsSidebar selectedId={recordingId} />
            {recording ? (
                <RecordingView key={recording.id} recording={recording} />
            ) : (
                <main className="flex min-w-0 flex-[999_1_560px] flex-col gap-5">
                    {!recordingId && (
                        <Panel className="items-start gap-3 py-10">
                            <h1 className="m-0 text-xl font-semibold">{t("analyze.pick")}</h1>
                            <p className="m-0 text-muted">
                                {t("analyze.pickHint")} <Link href="/capture">{t("analyze.pickLink")}</Link>
                            </p>
                        </Panel>
                    )}
                    {recordingId && loadError !== null && (
                        <ErrorNote title="error.open" error={loadError} onRetry={() => openRecording(recordingId)} />
                    )}
                    {recordingId && loadError === null && (
                        <Panel label={t("list.loading")}>
                            <Skeleton lines={5} />
                        </Panel>
                    )}
                </main>
            )}
        </div>
    );
}

export default function AnalyzePage() {
    return (
        <Suspense fallback={null}>
            <AnalyzeWorkspace />
        </Suspense>
    );
}
