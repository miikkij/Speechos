"use client";

import { fieldClass } from "@/components/ui";
import { LANGUAGES, type Language } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

/** Spoken language of a recording or of generated speech. */
export function LanguageSelect({
    value,
    onChange,
    disabled,
    label,
    stacked = false,
    languages = LANGUAGES,
}: {
    value: Language;
    onChange: (lang: Language) => void;
    disabled?: boolean;
    label: string;
    /** Label above a full-width field instead of beside it. */
    stacked?: boolean;
    languages?: Language[];
}) {
    const { t } = useI18n();
    return (
        <label className={`flex text-muted ${stacked ? "flex-col gap-1.5 text-xs" : "items-center gap-2 text-[13px]"}`}>
            {label}
            <select
                value={value}
                onChange={(e) => onChange(e.target.value as Language)}
                disabled={disabled}
                className={`${fieldClass} ${stacked ? "p-2.5 text-sm" : "px-2.5 py-1.5"}`}
            >
                {languages.map((l) => (
                    <option key={l} value={l}>
                        {t(`language.${l}`)}
                    </option>
                ))}
            </select>
        </label>
    );
}
