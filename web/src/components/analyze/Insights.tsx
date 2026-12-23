"use client";

import Link from "next/link";
import { ErrorNote } from "@/components/ErrorNote";
import { InlineEdit } from "@/components/InlineEdit";
import { Eyebrow, MeterRow, Panel, Skeleton, buttonSecondary } from "@/components/ui";
import type { AnalysisResult, RecordingDetail, TranscriptionResult } from "@/lib/api";
import { firstSentence } from "@/lib/errors";
import { emotionLabel, formatTime, type Speakers } from "@/lib/format";
import { useI18n, type I18n } from "@/lib/i18n";
import type { RecordingWork } from "@/lib/store";
import type { TextKey } from "@/lib/texts";

interface InsightsProps {
    recording: RecordingDetail;
    work: RecordingWork;
    speakers: Speakers;
    modelsLine: string | null;
    onAnalyze: () => void;
    onRenameSpeaker: (raw: string, name: string) => Promise<void>;
}

/** Words per minute over the transcribed segments — far more reliable than the onset-based estimate. */
function transcriptWpm(transcription: TranscriptionResult | null): number | null {
    if (!transcription?.segments.length) return null;
    let words = 0;
    let seconds = 0;
    for (const seg of transcription.segments) {
        words += seg.text.trim().split(/\s+/).filter(Boolean).length;
        seconds += Math.max(0, seg.end - seg.start);
    }
    return seconds > 1 ? (words / seconds) * 60 : null;
}

function rateNote(wpm: number): TextKey {
    if (wpm < 110) return "rate.slow";
    if (wpm > 170) return "rate.fast";
    return "rate.typical";
}

function summarize(analysis: AnalysisResult, speakers: Speakers, wpm: number | null, { t, number }: I18n): string {
    const parts: string[] = [];
    const { summary } = analysis.diarization;
    if (summary.num_speakers === 1) parts.push(t("summary.oneSpeaker"));
    if (summary.num_speakers > 1) {
        const total = Object.values(summary.speakers).reduce((a, b) => a + b, 0);
        const [topRaw, topSecs] = Object.entries(summary.speakers).sort((a, b) => b[1] - a[1])[0];
        parts.push(
            t("summary.speakers", {
                n: summary.num_speakers,
                name: speakers.get(topRaw)?.name ?? topRaw,
                share: total > 0 ? Math.round((topSecs / total) * 100) : 0,
            }),
        );
    }
    if (analysis.primary_emotion) {
        parts.push(t("summary.emotion", { emotion: emotionLabel(analysis.primary_emotion, t).toLowerCase() }));
    }
    if (wpm) parts.push(t("summary.pace", { pace: t(rateNote(wpm)), wpm: number(wpm) }));
    return parts.join(" ");
}

function Shell({ children }: { children: React.ReactNode }) {
    const { t } = useI18n();
    return (
        <aside aria-label={t("insights.title")} className="flex min-w-0 flex-[1_1_320px] flex-col gap-5">
            {children}
        </aside>
    );
}

export function Insights({ recording, work, speakers, modelsLine, onAnalyze, onRenameSpeaker }: InsightsProps) {
    const i18n = useI18n();
    const { t, number, languageName } = i18n;
    const { analysis, transcription } = recording;

    const failed = work.analyzeError !== null && (
        <ErrorNote title="error.analyze" error={work.analyzeError} onRetry={onAnalyze} />
    );

    if (!analysis) {
        return (
            <Shell>
                {failed}
                {work.analyzing ? (
                    <Panel className="gap-4">
                        <Eyebrow>{t("insights.voiceAnalysis")}</Eyebrow>
                        <p role="status" className="m-0 text-[13px] text-muted">
                            {t("insights.working")}
                        </p>
                        <Skeleton lines={5} />
                    </Panel>
                ) : (
                    <Panel className="items-start gap-3">
                        <Eyebrow>{t("insights.voiceAnalysis")}</Eyebrow>
                        <p className="m-0 text-[13px] text-muted">{t("insights.none")}</p>
                        <button type="button" onClick={onAnalyze} className={`${buttonSecondary} cursor-pointer`}>
                            {t("insights.start")}
                        </button>
                    </Panel>
                )}
            </Shell>
        );
    }

    const f = analysis.features;
    const emotions = [...analysis.emotions].sort((a, b) => b.score - a.score).slice(0, 5);
    const diar = analysis.diarization;
    const speakerTotals = Object.entries(diar.summary.speakers);
    const totalSpeech = speakerTotals.reduce((a, [, s]) => a + s, 0);
    const speechRatio = analysis.speech?.speech_ratio;
    const measuredWpm = transcriptWpm(transcription);
    const summary = summarize(analysis, speakers, measuredWpm, i18n);

    const voice: { label: TextKey; value: string; note: string }[] = [];
    if (f.pitch.mean_hz != null) {
        const range = f.pitch.min_hz != null && f.pitch.max_hz != null;
        voice.push({
            label: "voice.pitch",
            value: `${number(f.pitch.mean_hz)} Hz`,
            note: range ? t("voice.range", { range: `${number(f.pitch.min_hz ?? 0)}–${number(f.pitch.max_hz ?? 0)} Hz` }) : "",
        });
    }
    voice.push(
        {
            label: "voice.rate",
            value: measuredWpm ? t("voice.wpm", { n: number(measuredWpm) }) : "–",
            note: t(measuredWpm ? rateNote(measuredWpm) : "voice.needsTranscript"),
        },
        {
            label: "voice.loudness",
            value: `${number(f.energy.mean_db)} dB`,
            note: t("voice.range", { range: `${number(f.energy.dynamic_range_db)} dB` }),
        },
        {
            label: "voice.duration",
            value: formatTime(f.duration),
            note: speechRatio != null ? t("voice.speechShare", { share: Math.round(speechRatio * 100) }) : "",
        },
    );

    return (
        <Shell>
            {failed}
            {summary && (
                <Panel className="gap-3.5">
                    <Eyebrow>{t("insights.summary")}</Eyebrow>
                    <p className="m-0 text-[15px] leading-relaxed">
                        {summary}
                        {transcription?.language &&
                            (transcription.requested_language ?? "auto") === "auto" &&
                            ` ${t("summary.language", {
                                language: languageName(transcription.language),
                                share: Math.round(transcription.language_probability * 100),
                            })}`}
                    </p>
                </Panel>
            )}

            <Panel className="gap-3">
                <Eyebrow>{t("insights.speakers")}</Eyebrow>
                {analysis.diarization_available && speakerTotals.length > 0 ? (
                    <>
                        {speakerTotals.map(([raw, secs]) => {
                            const speaker = speakers.get(raw);
                            const share = totalSpeech > 0 ? secs / totalSpeech : 0;
                            return (
                                <div key={raw} className="flex flex-col gap-1">
                                    <InlineEdit
                                        value={recording.speaker_names[raw] ?? ""}
                                        placeholder={speaker?.name}
                                        label={t("speaker.rename", { name: speaker?.name ?? raw })}
                                        maxLength={100}
                                        onSave={(name) => onRenameSpeaker(raw, name)}
                                    >
                                        <span className="truncate text-[13px] font-medium">{speaker?.name ?? raw}</span>
                                    </InlineEdit>
                                    <span className="grid grid-cols-[minmax(0,1fr)_84px] items-center gap-2.5">
                                        <span className="h-2 overflow-hidden rounded bg-line">
                                            <span className="block h-full rounded" style={{ width: `${share * 100}%`, background: speaker?.color }} />
                                        </span>
                                        <span className="text-right font-mono text-xs text-muted">
                                            {formatTime(secs)} · {Math.round(share * 100)} %
                                        </span>
                                    </span>
                                </div>
                            );
                        })}
                    </>
                ) : (
                    <p className="m-0 text-[13px] text-muted">
                        {diar.error ? firstSentence(diar.error) : t(analysis.diarization_available ? "insights.noSpeakers" : "insights.speakersOff")}{" "}
                        <Link href="/models">{t("insights.chooseModel")}</Link>
                    </p>
                )}
            </Panel>

            <Panel className="gap-3">
                <Eyebrow>{t("insights.emotion")}</Eyebrow>
                {analysis.emotion_available && emotions.length > 0 ? (
                    <>
                        {emotions.map((e, i) => (
                            <MeterRow
                                key={e.label}
                                label={emotionLabel(e.label, t)}
                                value={`${Math.round(e.score * 100)} %`}
                                fraction={e.score}
                                color={i === 0 ? "var(--color-accent)" : "#5b6270"}
                                strong={i === 0}
                            />
                        ))}
                        <p className="m-0 text-xs text-faint">{t("insights.emotionNote")}</p>
                    </>
                ) : (
                    <p className="m-0 text-[13px] text-muted">
                        {analysis.emotion_error ? firstSentence(analysis.emotion_error) : t("insights.emotionOff")}{" "}
                        <Link href="/models">{t("insights.chooseModel")}</Link>
                    </p>
                )}
            </Panel>

            <Panel className="gap-3">
                <Eyebrow>{t("insights.voice")}</Eyebrow>
                <div className="grid grid-cols-2 gap-2.5">
                    {voice.map((v) => (
                        <div key={v.label} className="flex min-w-0 flex-col gap-0.5 rounded-[10px] bg-surface-2 p-3">
                            <span className="text-xs text-muted">{t(v.label)}</span>
                            <span className="font-mono text-lg font-semibold">{v.value}</span>
                            <span className="text-xs text-muted">{v.note}</span>
                        </div>
                    ))}
                </div>
                <details className="border-t border-line pt-2.5">
                    <summary className="flex min-h-8 cursor-pointer items-center text-[13px] text-muted">{t("insights.technical")}</summary>
                    <dl className="mt-2 mb-0 grid grid-cols-[minmax(0,1fr)_auto] gap-x-3 gap-y-1.5 text-[13px]">
                        {(
                            [
                                ["tech.tempo", `${number(f.tempo_bpm)} BPM`],
                                ["tech.brightness", `${number(f.spectral.centroid_mean_hz)} Hz`],
                                ["tech.syllables", number(f.speaking_rate.syllables_per_sec, 1)],
                                ["tech.time", `${number(analysis.processing_time, 1)} s`],
                            ] as const
                        ).map(([label, value]) => (
                            <div key={label} className="contents">
                                <dt className="text-muted">{t(label)}</dt>
                                <dd className="m-0 font-mono">{value}</dd>
                            </div>
                        ))}
                    </dl>
                </details>
            </Panel>

            <div className="flex flex-col items-start gap-2.5">
                <button type="button" onClick={onAnalyze} disabled={work.analyzing} className={`${buttonSecondary} min-h-9 cursor-pointer text-[13px]`}>
                    {t(work.analyzing ? "insights.busy" : "insights.again")}
                </button>
                {modelsLine && (
                    <p className="m-0 text-xs leading-relaxed text-faint">
                        {t("insights.models", { models: modelsLine })} <Link href="/models">{t("insights.changeModels")}</Link>
                    </p>
                )}
            </div>
        </Shell>
    );
}
