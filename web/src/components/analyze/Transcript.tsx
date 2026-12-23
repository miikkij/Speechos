"use client";

import { useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { PlayIcon, TrashIcon } from "@/components/Icons";
import { LanguageSelect } from "@/components/LanguageSelect";
import { Panel, Skeleton, buttonPrimary, buttonSecondary, fieldClass } from "@/components/ui";
import type { Language, RecordingDetail, TranscriptLine } from "@/lib/api";
import { formatTime, toPlainText, type Speakers } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import type { RecordingWork } from "@/lib/store";

interface TranscriptProps {
    recording: RecordingDetail;
    work: RecordingWork;
    currentTime: number;
    speakers: Speakers;
    language: Language;
    onLanguage: (language: Language) => void;
    onSeek: (seconds: number) => void;
    onTranscribe: () => void;
    /** null restores the original transcript. Rejects when saving failed. */
    onSaveLines: (lines: TranscriptLine[] | null) => Promise<void>;
}

const smallButton = `${buttonSecondary} min-h-9 cursor-pointer text-[13px]`;

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (on: boolean) => void }) {
    return (
        <label className="flex min-h-8 items-center gap-1.5 text-[13px] text-muted">
            <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="h-4 w-4 accent-accent" />
            {label}
        </label>
    );
}

function LineView({
    line,
    active,
    speakers,
    showTimes,
    showSpeakers,
    onSeek,
}: {
    line: TranscriptLine;
    active: boolean;
    speakers: Speakers;
    showTimes: boolean;
    showSpeakers: boolean;
    onSeek: (seconds: number) => void;
}) {
    const speaker = line.speaker ? speakers.get(line.speaker) : undefined;
    return (
        <button
            type="button"
            onClick={() => onSeek(line.start)}
            aria-current={active ? "true" : undefined}
            className={`flex w-full cursor-pointer items-start gap-x-3 gap-y-1 rounded-lg border px-3 py-2 text-left text-inherit max-sm:flex-col ${
                active ? "border-selected-line bg-selected" : "border-transparent hover:bg-surface-2"
            }`}
        >
            {(showTimes || showSpeakers) && (
                <span className="flex flex-none items-center gap-3 sm:pt-0.5">
                    {showTimes && <span className="font-mono text-xs text-faint sm:w-11">{formatTime(line.start)}</span>}
                    {showSpeakers && (
                        <span className="flex sm:w-28">
                            <span
                                className="max-w-full truncate rounded-full px-2 py-0.5 text-xs font-semibold text-bg max-sm:max-w-52"
                                style={{ background: speaker?.color ?? "#8b929c" }}
                            >
                                {speaker?.name ?? "—"}
                            </span>
                        </span>
                    )}
                </span>
            )}
            <span className="min-w-0 text-[15px] leading-relaxed break-words text-fg">{line.text}</span>
        </button>
    );
}

function LineEditor({
    line,
    speakers,
    onChange,
    onDelete,
    onSeek,
}: {
    line: TranscriptLine;
    speakers: Speakers;
    onChange: (line: TranscriptLine) => void;
    onDelete: () => void;
    onSeek: (seconds: number) => void;
}) {
    const { t } = useI18n();
    const time = formatTime(line.start);
    return (
        <li className="flex flex-col gap-1.5 rounded-lg border border-line px-3 py-2.5">
            <div className="flex items-center gap-2.5">
                <button
                    type="button"
                    onClick={() => onSeek(line.start)}
                    aria-label={t("transcript.playFrom", { time })}
                    className="flex h-8 cursor-pointer items-center gap-1.5 rounded-md px-2 font-mono text-xs text-muted hover:bg-surface-2 hover:text-fg"
                >
                    <PlayIcon size={12} />
                    {time}
                </button>
                {speakers.size > 0 && (
                    <select
                        value={line.speaker ?? ""}
                        aria-label={t("transcript.speakerAt", { time })}
                        onChange={(e) => onChange({ ...line, speaker: e.target.value || null })}
                        className={`${fieldClass} max-w-52 min-w-0 px-2 py-1 text-[13px]`}
                    >
                        <option value="">—</option>
                        {[...speakers].map(([raw, s]) => (
                            <option key={raw} value={raw}>
                                {s.name}
                            </option>
                        ))}
                    </select>
                )}
                <button
                    type="button"
                    onClick={onDelete}
                    aria-label={t("transcript.deleteLine", { time })}
                    className="ml-auto flex h-8 w-8 cursor-pointer items-center justify-center rounded-md text-muted hover:bg-surface-2 hover:text-bad"
                >
                    <TrashIcon size={14} />
                </button>
            </div>
            <textarea
                value={line.text}
                aria-label={t("transcript.textAt", { time })}
                maxLength={10_000}
                rows={Math.max(1, Math.ceil(line.text.length / 75))}
                onChange={(e) => onChange({ ...line, text: e.target.value })}
                className={`${fieldClass} field-sizing-content w-full resize-y px-2.5 py-1.5 text-[15px] leading-relaxed`}
            />
        </li>
    );
}

export function Transcript(props: TranscriptProps) {
    const { recording, work, currentTime, speakers, language, onLanguage, onSeek, onTranscribe, onSaveLines } = props;
    const { t, languageName } = useI18n();
    const [showTimes, setShowTimes] = useState(true);
    const [showSpeakers, setShowSpeakers] = useState(true);
    const [copied, setCopied] = useState(false);
    const [draft, setDraft] = useState<TranscriptLine[] | null>(null);
    const [saving, setSaving] = useState(false);
    const [saveError, setSaveError] = useState<unknown>(null);

    const lines = recording.lines;
    const hasSpeakers = Boolean(lines?.some((l) => l.speaker));
    const usedLanguage = recording.transcription?.requested_language;

    const copy = async () => {
        if (!lines) return;
        try {
            await navigator.clipboard.writeText(toPlainText(lines, speakers));
        } catch {
            return; // no clipboard access: do not claim it was copied
        }
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
    };

    const save = async (next: TranscriptLine[] | null) => {
        setSaving(true);
        setSaveError(null);
        try {
            await onSaveLines(next);
            setDraft(null);
        } catch (err) {
            setSaveError(err);
        } finally {
            setSaving(false);
        }
    };

    const transcribeAgain = () => {
        if (recording.lines_edited && !window.confirm(t("transcript.replaceConfirm"))) return;
        onTranscribe();
    };

    const setLine = (index: number, line: TranscriptLine) =>
        setDraft((prev) => prev && prev.map((l, i) => (i === index ? line : l)));

    return (
        <Panel label={t("transcript.title")} className="gap-3 max-sm:p-4">
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
                <h2 className="m-0 text-base font-semibold">
                    {t("transcript.title")}
                    {recording.lines_edited && !draft && (
                        <span className="ml-2 text-xs font-normal text-muted">{t("transcript.edited")}</span>
                    )}
                </h2>
                {draft ? (
                    <div className="flex flex-wrap gap-2">
                        <button type="button" disabled={saving} onClick={() => setDraft(null)} className={smallButton}>
                            {t("action.cancel")}
                        </button>
                        <button
                            type="button"
                            disabled={saving}
                            onClick={() => void save(draft)}
                            className={`${buttonPrimary} min-h-9 cursor-pointer px-4 text-[13px]`}
                        >
                            {t(saving ? "action.saving" : "action.save")}
                        </button>
                    </div>
                ) : (
                    lines &&
                    lines.length > 0 && (
                        <div className="flex flex-wrap items-center gap-x-3.5 gap-y-2">
                            <Toggle label={t("transcript.times")} checked={showTimes} onChange={setShowTimes} />
                            {hasSpeakers && (
                                <Toggle label={t("transcript.speakers")} checked={showSpeakers} onChange={setShowSpeakers} />
                            )}
                            <button type="button" onClick={() => void copy()} className={smallButton}>
                                {t(copied ? "transcript.copied" : "transcript.copy")}
                            </button>
                            <button type="button" onClick={() => setDraft(lines)} disabled={work.transcribing} className={smallButton}>
                                {t("transcript.edit")}
                            </button>
                        </div>
                    )
                )}
            </div>

            {work.transcribeError !== null && (
                <ErrorNote title="error.transcribe" error={work.transcribeError} onRetry={onTranscribe} />
            )}
            {saveError !== null && <ErrorNote title="error.save" error={saveError} />}

            {work.transcribing && !lines && (
                <>
                    <p role="status" className="m-0 text-[13px] text-muted">
                        {t("transcript.working")}
                    </p>
                    {work.preview ? (
                        <p className="m-0 text-[15px] leading-relaxed text-muted">{work.preview}</p>
                    ) : (
                        <Skeleton lines={5} />
                    )}
                </>
            )}
            {!work.transcribing && !lines && <p className="m-0 text-[13px] text-muted">{t("transcript.none")}</p>}
            {lines && lines.length === 0 && <p className="m-0 text-[13px] text-muted">{t("recording.noSpeech")}</p>}

            {draft ? (
                <ol className="m-0 flex list-none flex-col gap-2 p-0">
                    {draft.map((line, i) => (
                        <LineEditor
                            key={`${line.start}-${i}`}
                            line={line}
                            speakers={speakers}
                            onChange={(next) => setLine(i, next)}
                            onDelete={() => setDraft(draft.filter((_, j) => j !== i))}
                            onSeek={onSeek}
                        />
                    ))}
                </ol>
            ) : (
                lines &&
                lines.length > 0 && (
                    <ol className={`m-0 flex list-none flex-col gap-0.5 p-0 ${work.transcribing ? "opacity-60" : ""}`}>
                        {lines.map((line, i) => (
                            <li key={i}>
                                <LineView
                                    line={line}
                                    active={currentTime >= line.start && currentTime < line.end}
                                    speakers={speakers}
                                    showTimes={showTimes}
                                    showSpeakers={showSpeakers && hasSpeakers}
                                    onSeek={onSeek}
                                />
                            </li>
                        ))}
                    </ol>
                )
            )}

            {!draft && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-line pt-3">
                    <LanguageSelect value={language} onChange={onLanguage} label={t("language.spoken")} disabled={work.transcribing} />
                    <button type="button" onClick={transcribeAgain} disabled={work.transcribing} className={smallButton}>
                        {t(work.transcribing ? "transcript.busy" : lines ? "transcript.again" : "transcript.start")}
                    </button>
                    {recording.lines_edited && (
                        <button
                            type="button"
                            disabled={saving || work.transcribing}
                            onClick={() => {
                                if (window.confirm(t("transcript.restoreConfirm"))) void save(null);
                            }}
                            className={smallButton}
                        >
                            {t("transcript.restore")}
                        </button>
                    )}
                    {usedLanguage && usedLanguage !== "auto" && language !== "auto" && usedLanguage !== language && !work.transcribing && (
                        <p className="m-0 text-[13px] text-warn" role="status">
                            {t("transcript.otherLanguage", { language: languageName(usedLanguage) })}
                        </p>
                    )}
                </div>
            )}
        </Panel>
    );
}
