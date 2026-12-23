"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { LogoIcon } from "@/components/Icons";
import { fieldClass } from "@/components/ui";
import { useRecorder } from "@/hooks/useRecorder";
import { formatTime } from "@/lib/format";
import { UI_LANGUAGES, useI18n, type UiLanguage } from "@/lib/i18n";
import { useApp } from "@/lib/store";
import type { TextKey } from "@/lib/texts";

const NAV: { href: string; label: TextKey }[] = [
    { href: "/capture", label: "nav.capture" },
    { href: "/analyze", label: "nav.analyze" },
    { href: "/synthesize", label: "nav.synthesize" },
    { href: "/models", label: "nav.models" },
];

function StatusPill() {
    const { t, number } = useI18n();
    const { online, system } = useApp();
    const hw = system?.hardware;

    const short = online === null ? "status.connecting" : online ? "status.online" : "status.offline";
    let details = "";
    if (online === false) details = t("status.startApi");
    else if (online && hw) {
        const device = hw.gpu_available ? `GPU ${number(hw.vram_gb)}` : `CPU ${number(hw.ram_gb)}`;
        details = `${device} ${t("unit.gb")} · ${hw.tier}`;
    }

    const dot = online === false ? "bg-bad" : online ? "bg-ok" : "bg-faint";
    return (
        <div
            role="status"
            className="flex items-center gap-2 rounded-full border border-line-2 px-3 py-1.5 text-xs text-muted"
        >
            <span className={`h-2 w-2 rounded-full ${dot}`} aria-hidden="true" />
            <span>
                {t(short)}
                {details && <span className={online ? "max-lg:hidden" : ""}> · {details}</span>}
            </span>
        </div>
    );
}

/** Shows on other pages that the microphone is on, or that a recording still has to be saved. */
function RecordingPill() {
    const { t } = useI18n();
    const { finishRecording } = useApp();
    const { status, duration } = useRecorder();
    if (status !== "recording" && status !== "unsaved") return null;
    const on = status === "recording";
    return (
        <div className="flex items-center gap-2 rounded-full border border-rec bg-[#2a1613] py-1 pr-1 pl-3 text-[13px]">
            <Link href="/capture" className="flex items-center gap-2 text-fg no-underline hover:text-fg">
                {on && <span className="h-2 w-2 animate-pulse rounded-full bg-rec" aria-hidden="true" />}
                {on ? t("recorder.pill", { time: formatTime(duration) }) : t("recorder.unsavedPill")}
            </Link>
            {on && (
                <button
                    type="button"
                    onClick={() => void finishRecording()}
                    className="cursor-pointer rounded-full bg-rec px-3 py-1 font-semibold text-bg"
                >
                    {t("recorder.stop")}
                </button>
            )}
        </div>
    );
}

export function AppShell({ children }: { children: React.ReactNode }) {
    const pathname = usePathname();
    const { ui, setUi, t } = useI18n();

    return (
        <div className="min-h-screen bg-bg text-fg">
            <header className="flex flex-wrap items-center gap-x-7 gap-y-1.5 border-b border-line bg-chrome px-4 py-2 sm:px-6 md:py-3.5">
                <Link href="/capture" className="flex items-center gap-2.5 text-fg no-underline hover:text-fg">
                    <LogoIcon className="text-accent" />
                    <span className="text-base font-semibold tracking-tight">Speechos</span>
                </Link>
                <nav aria-label={t("nav.label")} className="-mx-2 flex gap-0.5 max-md:order-last max-md:w-[calc(100%+1rem)] max-md:justify-between md:gap-1">
                    {NAV.map((item) => {
                        const active = pathname.startsWith(item.href);
                        return (
                            <Link
                                key={item.href}
                                href={item.href}
                                aria-current={active ? "page" : undefined}
                                className={`rounded-lg px-2.5 py-2 font-medium no-underline md:px-3.5 ${
                                    active ? "bg-nav text-fg hover:text-fg" : "text-muted hover:text-fg"
                                }`}
                            >
                                {t(item.label)}
                            </Link>
                        );
                    })}
                </nav>
                <div className="ml-auto flex items-center gap-2 md:gap-3">
                    {!pathname.startsWith("/capture") && <RecordingPill />}
                    <StatusPill />
                    <select
                        aria-label={t("ui.language")}
                        value={ui}
                        onChange={(e) => setUi(e.target.value as UiLanguage)}
                        className={`${fieldClass} px-2 py-1.5 text-[13px]`}
                    >
                        {UI_LANGUAGES.map((l) => (
                            <option key={l.value} value={l.value} lang={l.value}>
                                {l.label}
                            </option>
                        ))}
                    </select>
                </div>
            </header>
            {children}
        </div>
    );
}
