"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { PlusIcon } from "@/components/Icons";
import { Eyebrow, fieldClass } from "@/components/ui";
import { getRecordings, type RecordingListItem } from "@/lib/api";
import { formatDate, formatTime, recordingName } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { useApp } from "@/lib/store";

const SEARCH_DELAY_MS = 250;

export function RecordingsSidebar({ selectedId }: { selectedId: string | null }) {
    const { t } = useI18n();
    const { recordingsVersion } = useApp();
    const [query, setQuery] = useState("");
    const [reload, setReload] = useState(0);
    /** `query` is the one the items belong to. */
    const [list, setList] = useState<{ items: RecordingListItem[]; query: string; error: unknown } | null>(null);

    useEffect(() => {
        let alive = true;
        const q = query.trim();
        const load = () =>
            getRecordings(q)
                .then((items) => alive && setList({ items, query: q, error: null }))
                .catch((err: unknown) => alive && setList({ items: [], query: q, error: err }));
        const id = setTimeout(load, q ? SEARCH_DELAY_MS : 0);
        return () => {
            alive = false;
            clearTimeout(id);
        };
    }, [recordingsVersion, query, reload]);

    return (
        <aside
            aria-label={t("list.title")}
            className="flex min-w-0 flex-[1_1_240px] flex-col gap-3 rounded-xl border border-line bg-surface p-4 max-md:order-last"
        >
            <div className="flex items-center justify-between gap-2">
                <Eyebrow>{t("list.title")}</Eyebrow>
                <Link
                    href="/capture"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-[13px] font-semibold text-bg no-underline hover:bg-accent-hover hover:text-bg"
                >
                    <PlusIcon />
                    {t("list.new")}
                </Link>
            </div>
            <label className="flex flex-col gap-1 text-xs text-muted">
                {t("list.search")}
                <input
                    type="search"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={t("list.searchHint")}
                    className={`${fieldClass} px-2.5 py-2 text-[13px]`}
                />
            </label>
            {list === null && <p className="m-0 text-[13px] text-muted">{t("list.loading")}</p>}
            {list?.error != null && (
                <ErrorNote title="error.list" error={list.error} onRetry={() => setReload((n) => n + 1)} />
            )}
            {list && list.error === null && list.items.length === 0 && (
                <p className="m-0 text-[13px] text-muted" role="status">
                    {list.query ? t("list.noMatches") : t("list.empty")}
                </p>
            )}
            <ul className="m-0 flex max-h-72 list-none flex-col gap-1 overflow-y-auto p-0 md:max-h-[calc(100vh-240px)]">
                {list?.items.map((rec) => {
                    const on = rec.id === selectedId;
                    return (
                        <li key={rec.id}>
                            <Link
                                href={`/analyze?r=${encodeURIComponent(rec.id)}`}
                                aria-current={on ? "true" : undefined}
                                className={`flex min-w-0 flex-col gap-0.5 rounded-lg border px-3 py-2.5 text-fg no-underline hover:text-fg ${
                                    on ? "border-selected-line bg-nav" : "border-transparent hover:bg-surface-2"
                                }`}
                            >
                                <span className="truncate font-medium">{recordingName(rec, t)}</span>
                                <span className="flex gap-2 font-mono text-xs text-muted">
                                    <span>{formatDate(rec.created_at)}</span>
                                    <span>{formatTime(rec.duration)}</span>
                                    {rec.language && <span>{rec.language.toUpperCase()}</span>}
                                </span>
                                {rec.snippet && (
                                    <span className={`text-xs text-muted ${list.query ? "line-clamp-3" : "truncate"}`}>{rec.snippet}</span>
                                )}
                            </Link>
                        </li>
                    );
                })}
            </ul>
        </aside>
    );
}
