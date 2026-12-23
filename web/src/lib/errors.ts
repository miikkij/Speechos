import { ApiError } from "@/lib/api";
import type { Translate } from "@/lib/i18n";

/** Words for an error from lib/api. The server explains its own errors in English; those are shown as they are. */
export function errorText(err: unknown, t: Translate): string {
    if (err instanceof ApiError) {
        if (err.status === 404) return t("error.gone");
        if (err.status === 413) return t("error.tooLarge");
        if (/^(Invalid audio|Could not decode audio)/.test(err.detail)) return t("error.notAudio");
        return err.detail ? firstSentence(err.detail) : t("error.server", { status: err.status });
    }
    if (err instanceof TypeError) return t("error.unreachable"); // fetch() could not connect
    return err instanceof Error && err.message ? err.message : t("error.unknown");
}

/** Model errors can carry pages of details; the first sentence says what is wrong. */
export function firstSentence(message: string): string {
    const first = message.split(/\n|(?<=\.)\s/)[0].trim();
    return first.length > 180 ? `${first.slice(0, 177)}…` : first;
}
