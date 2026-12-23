"use client";

import { useEffect, useRef, useState } from "react";
import { buttonSecondary } from "@/components/ui";

export interface MenuItem {
    label: string;
    onSelect: () => void;
    disabled?: boolean;
}

/** A button that opens a short list of actions. Closes on a choice, a click elsewhere, Escape or leaving with Tab. */
export function Menu({ label, icon, items }: { label: string; icon?: React.ReactNode; items: MenuItem[] }) {
    const [open, setOpen] = useState(false);
    const root = useRef<HTMLDivElement>(null);
    const button = useRef<HTMLButtonElement>(null);

    useEffect(() => {
        if (!open) return;
        const onPointer = (e: PointerEvent) => {
            if (!root.current?.contains(e.target as Node)) setOpen(false);
        };
        const onKey = (e: KeyboardEvent) => {
            if (e.key !== "Escape") return;
            setOpen(false);
            button.current?.focus();
        };
        document.addEventListener("pointerdown", onPointer);
        document.addEventListener("keydown", onKey);
        return () => {
            document.removeEventListener("pointerdown", onPointer);
            document.removeEventListener("keydown", onKey);
        };
    }, [open]);

    return (
        <div
            ref={root}
            className="relative"
            onBlur={(e) => {
                if (e.relatedTarget && !root.current?.contains(e.relatedTarget)) setOpen(false);
            }}
        >
            <button
                ref={button}
                type="button"
                aria-expanded={open}
                onClick={() => setOpen(!open)}
                className={buttonSecondary}
            >
                {icon}
                {label}
            </button>
            {open && (
                <ul className="absolute right-0 z-10 m-0 mt-1 flex w-56 list-none flex-col rounded-lg border border-line-2 bg-surface-2 p-1 shadow-lg max-sm:right-auto max-sm:left-0">
                    {items.map((item) => (
                        <li key={item.label}>
                            <button
                                type="button"
                                disabled={item.disabled}
                                onClick={() => {
                                    setOpen(false);
                                    item.onSelect();
                                }}
                                className="w-full cursor-pointer rounded-md px-3 py-2 text-left hover:bg-nav disabled:cursor-default disabled:opacity-50"
                            >
                                {item.label}
                            </button>
                        </li>
                    ))}
                </ul>
            )}
        </div>
    );
}
