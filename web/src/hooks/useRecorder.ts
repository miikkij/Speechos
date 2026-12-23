"use client";

import { useSyncExternalStore } from "react";
import { recorder, type RecorderState } from "@/lib/recorder";

export function useRecorder(): RecorderState {
    return useSyncExternalStore(recorder.subscribe, recorder.getState, recorder.getServerState);
}

/** Rolling input level history (0–1), newest last. Changes many times a second: use it in a small component. */
export function useLevels(): readonly number[] {
    return useSyncExternalStore(recorder.subscribeLevels, recorder.getLevels, recorder.getServerLevels);
}
