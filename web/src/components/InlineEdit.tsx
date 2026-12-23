"use client";

import { useState } from "react";
import { PencilIcon } from "@/components/Icons";
import { fieldClass } from "@/components/ui";
import { errorText } from "@/lib/errors";
import { useI18n } from "@/lib/i18n";

interface InlineEditProps {
    /** Shown when not editing. */
    children: React.ReactNode;
    /** Text in the field when editing starts. */
    value: string;
    placeholder?: string;
    /** Name of the edit button and the field, e.g. "Rename recording". */
    label: string;
    maxLength: number;
    /** Rejects when saving failed; the field then stays open. */
    onSave: (value: string) => Promise<void>;
    className?: string;
}

/** Text with a pencil. Enter or leaving the field saves, Escape cancels. */
export function InlineEdit({ children, value, placeholder, label, maxLength, onSave, className = "" }: InlineEditProps) {
    const { t } = useI18n();
    const [draft, setDraft] = useState<string | null>(null);
    const [error, setError] = useState<unknown>(null);

    const save = async () => {
        if (draft === null) return;
        if (draft.trim() === value) {
            setDraft(null);
            return;
        }
        try {
            await onSave(draft.trim());
            setDraft(null);
            setError(null);
        } catch (err) {
            setError(err);
        }
    };

    if (draft === null) {
        return (
            <span className={`flex min-w-0 items-center gap-1 ${className}`}>
                {children}
                <button
                    type="button"
                    aria-label={label}
                    title={label}
                    onClick={() => setDraft(value)}
                    className="flex h-8 w-8 flex-none cursor-pointer items-center justify-center rounded-md text-muted hover:bg-surface-2 hover:text-fg"
                >
                    <PencilIcon />
                </button>
            </span>
        );
    }
    return (
        <span className={`flex min-w-0 flex-col gap-1 ${className}`}>
            <input
                autoFocus
                type="text"
                value={draft}
                maxLength={maxLength}
                placeholder={placeholder}
                aria-label={label}
                onFocus={(e) => e.currentTarget.select()}
                onChange={(e) => setDraft(e.target.value)}
                onBlur={() => void save()}
                onKeyDown={(e) => {
                    if (e.key === "Enter") e.currentTarget.blur();
                    if (e.key === "Escape") {
                        setDraft(null);
                        setError(null);
                    }
                }}
                className={`${fieldClass} w-full min-w-0 px-2.5 py-1.5 text-sm font-normal`}
            />
            {error !== null && (
                <span role="alert" className="text-xs font-normal text-bad">
                    {t("error.save")} {errorText(error, t)}
                </span>
            )}
        </span>
    );
}
