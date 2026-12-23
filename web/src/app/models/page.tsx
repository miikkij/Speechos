"use client";

import { useEffect, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { Panel } from "@/components/ui";
import { getModelOptions, switchModel, type ModelOption, type ModelOptionsResponse } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { describeModel, modelKey } from "@/lib/models";
import { useApp } from "@/lib/store";
import type { TextKey } from "@/lib/texts";

const CATEGORIES: { key: string; title: TextKey; desc: TextKey }[] = [
    { key: "stt", title: "category.stt", desc: "category.sttDesc" },
    { key: "stt_fi", title: "category.sttFi", desc: "category.sttFiDesc" },
    { key: "diarization", title: "category.diarization", desc: "category.diarizationDesc" },
    { key: "emotion", title: "category.emotion", desc: "category.emotionDesc" },
    { key: "tts", title: "category.tts", desc: "category.ttsDesc" },
    { key: "vad", title: "category.vad", desc: "category.vadDesc" },
];

const COLLAPSED = 4;

function CategoryCard({
    title,
    desc,
    category,
    data,
    onSwitched,
}: {
    title: string;
    desc: string;
    category: string;
    data: ModelOptionsResponse;
    onSwitched: (category: string, engine: string, model: string) => void;
}) {
    const { t, ui } = useI18n();
    const [expanded, setExpanded] = useState(false);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState<unknown>(null);
    const options = data.options[category] ?? [];
    const current = data.current[category];
    const isActive = (o: ModelOption) => Boolean(current) && modelKey(o) === modelKey(current);

    if (options.length === 0) return null;

    // Active first, then usable ones, then the rest
    const rank = (o: ModelOption) => (isActive(o) ? 0 : o.installed === false ? 2 : 1);
    const sorted = [...options].sort((a, b) => rank(a) - rank(b));
    const visible = expanded ? sorted : sorted.slice(0, COLLAPSED);

    const choose = async (engine: string, model: string) => {
        setBusy(true);
        setError(null);
        try {
            await switchModel(category, engine, model);
            onSwitched(category, engine, model);
        } catch (err) {
            setError(err);
        } finally {
            setBusy(false);
        }
    };

    const status = (o: ModelOption, docker: boolean): string => {
        if (o.installed === false) return t("model.notInstalled");
        if (o.downloaded === false) return t(isActive(o) ? "model.activeDownloads" : "model.downloads");
        if (isActive(o)) return t("model.active");
        return docker ? "Docker" : t("model.ready");
    };

    return (
        <Panel className="min-w-0 gap-2.5 max-sm:p-4">
            <div className="flex flex-col gap-0.5">
                <h2 className="m-0 text-base font-semibold">{title}</h2>
                <span className="text-[13px] text-muted">{desc}</span>
            </div>
            <fieldset className="m-0 flex min-w-0 flex-col gap-1.5 border-0 p-0" disabled={busy}>
                <legend className="sr-only">{title}</legend>
                {visible.map((o) => {
                    const on = isActive(o);
                    const missing = o.installed === false;
                    const { name, note, docker } = describeModel(o, ui);
                    return (
                        <label
                            key={modelKey(o)}
                            className={`flex items-center gap-3 rounded-[10px] border-[1.5px] p-3 ${
                                on ? "border-accent bg-selected" : "border-line-2 bg-surface-2"
                            } ${missing ? "cursor-not-allowed opacity-75" : "cursor-pointer hover:border-line-3"}`}
                        >
                            <input
                                type="radio"
                                name={category}
                                checked={on}
                                disabled={missing}
                                onChange={() => void choose(o.engine, o.model)}
                                className="h-4 w-4 flex-none accent-accent"
                            />
                            <span className="flex min-w-0 flex-auto flex-col">
                                <span className="font-medium">{name}</span>
                                {note && <span className="text-xs text-muted">{note}</span>}
                            </span>
                            {o.engine !== "none" && (
                                <span
                                    className={`max-w-[45%] rounded-full px-2.5 py-0.5 text-center text-xs ${
                                        on
                                            ? "bg-accent font-semibold text-bg"
                                            : missing
                                              ? "border border-dashed border-[#4a505a] text-muted"
                                              : "border border-line-3 text-[#c9cdd3]"
                                    }`}
                                >
                                    {status(o, docker)}
                                </span>
                            )}
                        </label>
                    );
                })}
            </fieldset>
            {sorted.length > COLLAPSED && (
                <button
                    type="button"
                    aria-expanded={expanded}
                    onClick={() => setExpanded(!expanded)}
                    className="cursor-pointer self-start py-1 text-[13px] text-accent hover:text-accent-hover"
                >
                    {expanded ? t("model.showFewer") : t("model.showMore", { n: sorted.length - COLLAPSED })}
                </button>
            )}
            {error !== null && <ErrorNote title="error.switchModel" error={error} />}
        </Panel>
    );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
    return (
        <div className="flex flex-col gap-0.5">
            <dt className="text-xs text-muted">{label}</dt>
            <dd className="m-0 text-[15px] font-medium">{children}</dd>
        </div>
    );
}

const codeClass = "rounded bg-surface-2 px-1.5 py-0.5 font-mono text-fg";

export default function ModelsPage() {
    const { t, number } = useI18n();
    const { system } = useApp();
    const [data, setData] = useState<ModelOptionsResponse | null>(null);
    const [error, setError] = useState<unknown>(null);
    const [reload, setReload] = useState(0);

    useEffect(() => {
        getModelOptions()
            .then((next) => {
                setData(next);
                setError(null);
            })
            .catch((err: unknown) => setError(err));
    }, [reload]);

    const onSwitched = (category: string, engine: string, model: string) => {
        setData((prev) => (prev ? { ...prev, current: { ...prev.current, [category]: { engine, model } } } : prev));
    };

    const hw = system?.hardware;
    const gb = t("unit.gb");

    return (
        <main className="mx-auto flex max-w-[1400px] flex-col gap-6 px-4 py-8 sm:px-6">
            <div>
                <h1 className="m-0 text-[26px] font-semibold tracking-tight">{t("models.title")}</h1>
                <p className="mt-1.5 mb-0 max-w-[75ch] text-[15px] text-muted">{t("models.intro")}</p>
            </div>

            {error !== null && <ErrorNote title="error.models" error={error} onRetry={() => setReload((n) => n + 1)} />}

            {hw && system && (
                <section
                    aria-label={t("models.hardware")}
                    className="flex flex-wrap items-end gap-x-10 gap-y-5 rounded-xl border border-line bg-surface p-5 max-sm:p-4"
                >
                    <dl className="m-0 flex flex-wrap gap-x-10 gap-y-4">
                        <Fact label={t("models.tier")}>
                            <span className="font-mono">{hw.tier}</span>
                        </Fact>
                        <Fact label={t(hw.gpu_available ? "models.gpu" : "models.cpu")}>
                            {hw.gpu_available
                                ? `${hw.gpu_name ?? "GPU"} · ${number(hw.vram_gb)} ${gb}`
                                : t("models.cores", { n: hw.cpu_cores })}
                        </Fact>
                        <Fact label={t("models.memory")}>
                            {number(hw.ram_gb)} {gb}
                        </Fact>
                        <Fact label={t("models.loaded")}>{system.models.loaded.length}</Fact>
                    </dl>
                    <p className="m-0 min-w-[240px] flex-1 text-[13px] text-muted">
                        {t("models.override")} <code className={codeClass}>SPEECHOS_TIER=gpu-12gb</code>
                    </p>
                </section>
            )}

            {!data && error === null && <p role="status" className="m-0 text-[13px] text-muted">{t("status.loading")}</p>}
            {data && (
                <div className="grid items-start gap-5" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(min(400px, 100%), 1fr))" }}>
                    {CATEGORIES.map((c) => (
                        <CategoryCard key={c.key} title={t(c.title)} desc={t(c.desc)} category={c.key} data={data} onSwitched={onSwitched} />
                    ))}
                </div>
            )}

            <p className="m-0 text-[13px] text-muted">
                {t("models.install")} <code className={codeClass}>uv sync --extra gpu</code>
            </p>
        </main>
    );
}
