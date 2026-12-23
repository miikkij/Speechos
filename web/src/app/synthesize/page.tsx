"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { PauseIcon, PlayIcon, SpeakerIcon } from "@/components/Icons";
import { LanguageSelect } from "@/components/LanguageSelect";
import { Eyebrow, Panel, buttonPrimary, buttonSecondary, fieldClass } from "@/components/ui";
import { Waveform } from "@/components/Waveform";
import { useAudioElement } from "@/hooks/useAudioElement";
import { usePeaks } from "@/hooks/usePeaks";
import { getModelOptions, switchModel, synthesize, type ModelOption } from "@/lib/api";
import { formatTime, wavSampleRate } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { modelKey } from "@/lib/models";
import { useApp } from "@/lib/store";
import type { TextKey } from "@/lib/texts";
import { speaksLanguage, toVoices, type Voice } from "@/lib/voices";

const MAX_CHARS = 10000;

function ClipRow({ text, voice, blob }: { text: string; voice: string; blob: Blob }) {
    const { t } = useI18n();
    const { attach: attachAudio, ...audio } = useAudioElement(blob);
    return (
        <li className="flex flex-wrap items-center gap-3 rounded-[10px] border border-line bg-surface px-3.5 py-2.5">
            <button
                type="button"
                onClick={audio.toggle}
                aria-label={t(audio.playing ? "player.pause" : "player.play")}
                className="flex h-9 w-9 flex-none cursor-pointer items-center justify-center rounded-full border border-line-2 bg-surface-2 text-fg"
            >
                {audio.playing ? <PauseIcon size={14} /> : <PlayIcon size={14} />}
            </button>
            <span className="min-w-0 flex-[1_1_200px] truncate">{text}</span>
            <span className="text-xs text-muted">{voice}</span>
            <audio ref={attachAudio} src={audio.src} {...audio.bind} />
        </li>
    );
}

/** "F2" → "Woman 2" / "Nainen 2" */
function useVariantName(): (variant: string) => string {
    const { t } = useI18n();
    return (variant) => {
        const match = /^([FM])(\d+)$/.exec(variant);
        return match ? t(match[1] === "F" ? "voice.woman" : "voice.man", { n: match[2] }) : variant;
    };
}

interface VoiceCardProps {
    voice: Voice;
    selected: boolean;
    disabled: boolean;
    variant: string;
    onPick: () => void;
    onVariant: (variant: string) => void;
}

function VoiceCard({ voice, selected, disabled, variant, onPick, onVariant }: VoiceCardProps) {
    const { t } = useI18n();
    const variantName = useVariantName();
    const tags = [
        ...(voice.installed ? [] : [t("model.notInstalled")]),
        ...(voice.installed && voice.downloads ? [t("model.downloads")] : []),
        ...voice.tags,
    ];
    return (
        <div
            className={`flex flex-col gap-2.5 rounded-[10px] border-[1.5px] p-3.5 ${
                selected ? "border-accent bg-selected" : "border-line-2 bg-surface-2 hover:border-line-3"
            } ${voice.installed ? "" : "opacity-75"}`}
        >
            <label className={`flex items-start gap-3 ${voice.installed ? "cursor-pointer" : "cursor-not-allowed"}`}>
                <input
                    type="radio"
                    name="voice"
                    checked={selected}
                    disabled={disabled || !voice.installed}
                    onChange={onPick}
                    className="mt-1 h-4 w-4 flex-none accent-accent"
                />
                <span className="flex min-w-0 flex-col gap-1">
                    <span className="text-[15px] font-semibold">{voice.name}</span>
                    {voice.note && <span className="text-xs leading-relaxed text-muted">{voice.note}</span>}
                    {tags.length > 0 && (
                        <span className="mt-0.5 flex flex-wrap gap-1.5">
                            {tags.map((tag) => (
                                <span key={tag} className="rounded-full border border-line-3 px-2 py-0.5 text-[11px] text-[#c9cdd3]">
                                    {tag}
                                </span>
                            ))}
                        </span>
                    )}
                </span>
            </label>
            {selected && voice.variants.length > 0 && (
                <label className="ml-7 flex items-center gap-2 text-[13px] text-muted">
                    {t("voice.variant")}
                    <select value={variant} onChange={(e) => onVariant(e.target.value)} className={`${fieldClass} px-2 py-1.5 text-[13px]`}>
                        {voice.variants.map((v) => (
                            <option key={v} value={v}>
                                {variantName(v)}
                            </option>
                        ))}
                    </select>
                </label>
            )}
        </div>
    );
}

export default function SynthesizePage() {
    const { t, ui, number } = useI18n();
    const { language, setLanguage, clips, addClip } = useApp();
    const variantName = useVariantName();
    const [text, setText] = useState("");
    const [speed, setSpeed] = useState(1);
    const [options, setOptions] = useState<ModelOption[]>([]);
    const [current, setCurrent] = useState("");
    const [chosenVariant, setChosenVariant] = useState("");
    const [showAll, setShowAll] = useState(false);
    const [switching, setSwitching] = useState(false);
    const [generating, setGenerating] = useState(false);
    const [failure, setFailure] = useState<{ title: TextKey; error: unknown; retry?: () => void } | null>(null);
    const [reload, setReload] = useState(0);
    const [result, setResult] = useState<{ blob: Blob; voice: string; seconds: number; sampleRate: number | null } | null>(null);

    const peaks = usePeaks(result?.blob ?? null, 90);
    const { attach: attachAudio, ...audio } = useAudioElement(result?.blob ?? null);

    useEffect(() => {
        getModelOptions()
            .then((data) => {
                setOptions(data.options.tts ?? []);
                setCurrent(data.current.tts ? modelKey(data.current.tts) : "");
                setFailure(null);
            })
            .catch((error: unknown) =>
                setFailure({ title: "error.voices", error, retry: () => setReload((n) => n + 1) }),
            );
    }, [reload]);

    const voices = useMemo(() => toVoices(options, ui, t), [options, ui, t]);
    const shown = useMemo(() => {
        const list = showAll ? voices : voices.filter((v) => speaksLanguage(v, language));
        // Installed voices first, then the rest
        return [...list].sort((a, b) => Number(b.installed) - Number(a.installed));
    }, [voices, showAll, language]);

    const selected = voices.find((v) => v.key === current);
    const variants = selected?.variants ?? [];
    const variant = variants.includes(chosenVariant) ? chosenVariant : (variants[0] ?? "");
    // The API uses another voice of the same engine when the chosen one does not speak the language (Piper)
    const otherLanguage = Boolean(selected && language !== "auto" && !speaksLanguage(selected, language));

    const pick = async (voice: Voice) => {
        const previous = current;
        setCurrent(voice.key);
        setSwitching(true);
        setFailure(null);
        try {
            await switchModel("tts", voice.engine, voice.model);
        } catch (error) {
            setCurrent(previous);
            setFailure({ title: "error.switchVoice", error });
        } finally {
            setSwitching(false);
        }
    };

    const generate = async () => {
        if (!text.trim()) return;
        setGenerating(true);
        setFailure(null);
        const t0 = performance.now();
        try {
            const blob = await synthesize(text, { language, speed: selected?.fixedSpeed ? 1 : speed, voice: variant || undefined });
            const voiceName = [selected?.name ?? t("voice.default"), variant && variantName(variant)].filter(Boolean).join(" · ");
            const seconds = (performance.now() - t0) / 1000;
            const sampleRate = await wavSampleRate(blob).catch(() => null);
            setResult({ blob, voice: voiceName, seconds, sampleRate });
            addClip({ text: text.trim(), voice: voiceName, blob });
            // The model is on disk now
            setOptions((prev) => prev.map((o) => (modelKey(o) === current ? { ...o, downloaded: true } : o)));
        } catch (error) {
            setFailure({ title: "error.synthesize", error });
        } finally {
            setGenerating(false);
        }
    };

    const earlier = clips.slice(result ? 1 : 0);

    return (
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-start gap-6 px-4 py-8 sm:px-6">
            <main className="flex min-w-0 flex-[999_1_560px] flex-col gap-5">
                <div>
                    <h1 className="m-0 text-[26px] font-semibold tracking-tight">{t("tts.title")}</h1>
                    <p className="mt-1.5 mb-0 text-[15px] text-muted">{t("tts.intro")}</p>
                </div>

                <Panel label={t("tts.compose")} className="gap-3.5 max-sm:p-4">
                    <label className="flex flex-col gap-2 text-xs text-muted">
                        {t("tts.text")}
                        <textarea
                            value={text}
                            onChange={(e) => setText(e.target.value)}
                            rows={6}
                            maxLength={MAX_CHARS}
                            placeholder={t("tts.placeholder")}
                            className="resize-y rounded-[10px] border border-line-2 bg-bg p-3.5 text-base leading-relaxed text-fg"
                        />
                    </label>
                    <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
                        <LanguageSelect value={language} onChange={setLanguage} label={t("tts.language")} />
                        <label className="flex items-center gap-2.5 text-[13px] text-muted">
                            {t("player.speed")}
                            <input
                                type="range"
                                min={0.5}
                                max={1.5}
                                step={0.05}
                                value={selected?.fixedSpeed ? 1 : speed}
                                disabled={selected?.fixedSpeed}
                                onChange={(e) => setSpeed(Number(e.target.value))}
                                className="w-32 accent-accent disabled:opacity-50"
                            />
                            <span className="font-mono text-fg">
                                {selected?.fixedSpeed ? t("tts.fixedSpeed") : `${number(speed, 2)}×`}
                            </span>
                        </label>
                        <span className="font-mono text-xs text-faint">
                            {number(text.length)} / {number(MAX_CHARS)}
                        </span>
                        <button
                            type="button"
                            onClick={() => void generate()}
                            disabled={generating || switching || !text.trim()}
                            className={`${buttonPrimary} ml-auto cursor-pointer`}
                        >
                            <SpeakerIcon />
                            {t(generating ? "tts.generating" : "tts.generate")}
                        </button>
                    </div>
                    {generating && selected?.downloads && (
                        <p role="status" className="m-0 text-[13px] text-muted">
                            {t("tts.downloading")}
                        </p>
                    )}
                    {otherLanguage && <p className="m-0 text-[13px] text-warn">{t("tts.otherLanguage")}</p>}
                    {failure && <ErrorNote title={failure.title} error={failure.error} onRetry={failure.retry} />}
                </Panel>

                {result && (
                    <Panel label={t("tts.result")} className="gap-3.5 max-sm:p-4">
                        <div className="flex flex-wrap items-center gap-3.5">
                            <button
                                type="button"
                                onClick={audio.toggle}
                                aria-label={t(audio.playing ? "player.pause" : "player.play")}
                                className="flex h-11 w-11 flex-none cursor-pointer items-center justify-center rounded-full bg-accent text-bg hover:bg-accent-hover"
                            >
                                {audio.playing ? <PauseIcon /> : <PlayIcon />}
                            </button>
                            <div className="min-w-0 flex-[1_1_200px]">
                                <Waveform
                                    values={peaks?.values ?? null}
                                    duration={audio.duration || peaks?.duration || 0}
                                    currentTime={audio.currentTime}
                                    onSeek={(time) => audio.seek(time)}
                                    height={44}
                                />
                            </div>
                            <span className="font-mono text-[13px] text-muted">{formatTime(audio.duration || peaks?.duration || 0)}</span>
                            {audio.src && (
                                <a href={audio.src} download="speechos-tts.wav" className={`${buttonSecondary} no-underline hover:text-fg`}>
                                    {t("tts.download")}
                                </a>
                            )}
                            <audio ref={attachAudio} src={audio.src} {...audio.bind} />
                        </div>
                        <p className="m-0 text-xs text-faint">
                            {result.voice} · {t("tts.generatedIn", { seconds: number(result.seconds, 1) })}
                            {result.sampleRate ? ` · ${number(result.sampleRate / 1000, result.sampleRate % 1000 ? 1 : 0)} kHz` : ""}
                        </p>
                    </Panel>
                )}

                {earlier.length > 0 && (
                    <section aria-label={t("tts.earlier")} className="flex flex-col gap-2">
                        <Eyebrow>{t("tts.earlier")}</Eyebrow>
                        <ul className="m-0 flex list-none flex-col gap-2 p-0">
                            {earlier.map((c) => (
                                <ClipRow key={c.id} text={c.text} voice={c.voice} blob={c.blob} />
                            ))}
                        </ul>
                    </section>
                )}
            </main>

            <aside aria-label={t("voice.title")} className="flex min-w-0 flex-[1_1_340px] flex-col gap-3 rounded-xl border border-line bg-surface p-5 max-sm:p-4">
                <fieldset className="m-0 flex min-w-0 flex-col gap-2 border-0 p-0">
                    <legend className="mb-3 p-0 text-base font-semibold">{t("voice.title")}</legend>
                    {shown.map((v) => (
                        <VoiceCard
                            key={v.key}
                            voice={v}
                            selected={v.key === current}
                            disabled={switching || generating}
                            variant={variant}
                            onPick={() => void pick(v)}
                            onVariant={setChosenVariant}
                        />
                    ))}
                    {voices.length === 0 && failure === null && <p role="status" className="m-0 text-[13px] text-muted">{t("status.loading")}</p>}
                    {voices.length > 0 && shown.length === 0 && <p className="m-0 text-[13px] text-muted">{t("voice.noneForLanguage")}</p>}
                </fieldset>
                <label className="flex min-h-8 items-center gap-2 text-[13px] text-muted">
                    <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} className="h-4 w-4 accent-accent" />
                    {t("voice.showAll")}
                </label>
                <p className="m-0 text-xs leading-relaxed text-faint">
                    {t("voice.benchNote")} <Link href="/models">{t("voice.more")}</Link>
                </p>
            </aside>
        </div>
    );
}
