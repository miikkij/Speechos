"use client";

import { useCallback, useEffect, useMemo, useSyncExternalStore } from "react";
import { en, fi, type TextKey } from "@/lib/texts";

/** Language of the user interface. The spoken language of recordings is a separate setting (useLanguage). */
export type UiLanguage = "fi" | "en";

export const UI_LANGUAGES: { value: UiLanguage; label: string }[] = [
    { value: "fi", label: "Suomi" },
    { value: "en", label: "English" },
];

const STORAGE_KEY = "speechos.ui";
const CHANGE_EVENT = "speechos:ui";
const DEFAULT_UI: UiLanguage = "fi";
let inMemory: UiLanguage | null = null;

function read(): UiLanguage {
    try {
        const stored = window.localStorage.getItem(STORAGE_KEY);
        if (stored === "fi" || stored === "en") return stored;
    } catch {
        // storage is blocked: keep the choice for this page only
    }
    return inMemory ?? DEFAULT_UI;
}

function subscribe(onChange: () => void): () => void {
    window.addEventListener("storage", onChange);
    window.addEventListener(CHANGE_EVENT, onChange);
    return () => {
        window.removeEventListener("storage", onChange);
        window.removeEventListener(CHANGE_EVENT, onChange);
    };
}

export type Values = Record<string, string | number>;
export type Translate = (key: TextKey, values?: Values) => string;

function translate(ui: UiLanguage, key: TextKey, values?: Values): string {
    const text = (ui === "fi" ? fi : en)[key];
    return values ? text.replace(/\{(\w+)\}/g, (all, name: string) => String(values[name] ?? all)) : text;
}

export interface I18n {
    ui: UiLanguage;
    setUi: (ui: UiLanguage) => void;
    t: Translate;
    /** 0.123 → "0,1" in Finnish, "0.1" in English */
    number: (value: number, digits?: number) => string;
    /** "fi" → "suomi" / "Finnish" */
    languageName: (code: string) => string;
}

export function useI18n(): I18n {
    const ui = useSyncExternalStore(subscribe, read, () => DEFAULT_UI);

    useEffect(() => {
        document.documentElement.lang = ui;
    }, [ui]);

    const setUi = useCallback((next: UiLanguage) => {
        inMemory = next;
        try {
            window.localStorage.setItem(STORAGE_KEY, next);
        } catch {
            // the event below still updates this tab
        }
        window.dispatchEvent(new Event(CHANGE_EVENT));
    }, []);

    return useMemo(() => {
        const names = new Intl.DisplayNames([ui], { type: "language" });
        return {
            ui,
            setUi,
            t: (key, values) => translate(ui, key, values),
            number: (value, digits = 0) =>
                value.toLocaleString(ui === "fi" ? "fi-FI" : "en-GB", {
                    minimumFractionDigits: digits,
                    maximumFractionDigits: digits,
                }),
            languageName: (code) => {
                try {
                    return names.of(code) ?? code;
                } catch {
                    return code;
                }
            },
        };
    }, [ui, setUi]);
}
