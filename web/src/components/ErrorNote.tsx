"use client";

import { errorText } from "@/lib/errors";
import { useI18n } from "@/lib/i18n";
import type { TextKey } from "@/lib/texts";
import { buttonSecondary } from "@/components/ui";

/** What failed, why, and a way to try again. */
export function ErrorNote({ title, error, onRetry }: { title: TextKey; error: unknown; onRetry?: () => void }) {
    const { t } = useI18n();
    return (
        <div role="alert" className="flex flex-wrap items-center gap-3 rounded-[10px] border border-[#5a2f2a] bg-[#241614] px-3.5 py-2.5 text-[13px]">
            <p className="m-0 min-w-0 flex-[1_1_220px] break-words">
                <span className="font-semibold text-bad">{t(title)}</span> {errorText(error, t)}
            </p>
            {onRetry && (
                <button type="button" onClick={onRetry} className={`${buttonSecondary} min-h-9 text-[13px]`}>
                    {t("action.retry")}
                </button>
            )}
        </div>
    );
}
