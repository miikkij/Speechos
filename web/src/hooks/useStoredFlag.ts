"use client";

import { useCallback, useSyncExternalStore } from "react";

const CHANGE_EVENT = "speechos:flag";
const inMemory = new Map<string, boolean>(); // used when localStorage is blocked

function read(key: string): boolean | null {
    try {
        const stored = window.localStorage.getItem(key);
        if (stored !== null) return stored === "1";
    } catch {
        // fall through
    }
    return inMemory.get(key) ?? null;
}

function subscribe(onChange: () => void): () => void {
    window.addEventListener("storage", onChange);
    window.addEventListener(CHANGE_EVENT, onChange);
    return () => {
        window.removeEventListener("storage", onChange);
        window.removeEventListener(CHANGE_EVENT, onChange);
    };
}

/** An on/off choice remembered in the browser. `fallback` applies until the user has chosen. */
export function useStoredFlag(name: string, fallback: boolean): [boolean, (on: boolean) => void] {
    const key = `speechos.${name}`;
    const stored = useSyncExternalStore(
        subscribe,
        () => read(key),
        () => null,
    );
    const set = useCallback(
        (on: boolean) => {
            inMemory.set(key, on);
            try {
                window.localStorage.setItem(key, on ? "1" : "0");
            } catch {
                // the event below still updates this page
            }
            window.dispatchEvent(new Event(CHANGE_EVENT));
        },
        [key],
    );
    return [stored ?? fallback, set];
}
