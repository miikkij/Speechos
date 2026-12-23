"use client";

import { useEffect, useState } from "react";

export interface AudioDevice {
    deviceId: string;
    label: string;
}

/**
 * Microphones to choose from. Browsers name them only after the user has allowed the microphone, and asking for
 * that on page load would be rude, so the list stays empty until the first recording (`allowed` changes then).
 */
export function useAudioDevices(allowed: boolean): AudioDevice[] {
    const [devices, setDevices] = useState<AudioDevice[]>([]);

    useEffect(() => {
        const media = navigator.mediaDevices as MediaDevices | undefined; // missing on plain http
        if (!media) return;
        let alive = true;
        const refresh = () => {
            media
                .enumerateDevices()
                .then((all) => {
                    if (!alive) return;
                    setDevices(
                        all
                            .filter((d) => d.kind === "audioinput" && d.label && d.deviceId)
                            .map((d) => ({ deviceId: d.deviceId, label: d.label })),
                    );
                })
                .catch(() => undefined);
        };
        refresh();
        media.addEventListener("devicechange", refresh);
        return () => {
            alive = false;
            media.removeEventListener("devicechange", refresh);
        };
    }, [allowed]);

    return devices;
}
