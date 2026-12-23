import { liveTranscriptionUrl, type Language } from "@/lib/api";

/**
 * Microphone recorder. It lives outside React, so a recording goes on while the user looks at other pages.
 * React reads it with useRecorder().
 */

export type RecorderStatus =
    | "idle"
    | "starting"
    | "recording"
    /** Stopped, being sent to the server. */
    | "saving"
    /** Saving failed; the audio is still in memory. */
    | "unsaved";

export type RecorderError = "blocked" | "no-device" | "unsupported" | "failed";

export type LiveStatus = "off" | "connecting" | "on" | "error";

export interface RecorderState {
    status: RecorderStatus;
    /** Whole seconds. */
    duration: number;
    error: RecorderError | null;
    live: { status: LiveStatus; committed: string; partial: string; message: string };
}

export interface StartOptions {
    deviceId?: string;
    language: Language;
    /** Show text while speaking. */
    live: boolean;
}

export const LEVEL_BARS = 48;
const LEVEL_INTERVAL_MS = 60;
const SILENT_LEVELS: readonly number[] = Array<number>(LEVEL_BARS).fill(0);
const NO_LIVE: RecorderState["live"] = { status: "off", committed: "", partial: "", message: "" };
const IDLE: RecorderState = { status: "idle", duration: 0, error: null, live: NO_LIVE };

// Resamples the microphone to 16 kHz by averaging and posts 100 ms of 16-bit samples at a time
const PCM_WORKLET = `
class Pcm16k extends AudioWorkletProcessor {
    constructor() {
        super();
        this.step = sampleRate / 16000;
        this.sum = 0; this.count = 0; this.position = 0;
        this.out = new Int16Array(1600); this.filled = 0;
    }
    process(inputs) {
        const channel = inputs[0][0];
        if (!channel) return true;
        for (let i = 0; i < channel.length; i++) {
            this.sum += channel[i]; this.count++; this.position++;
            if (this.position < this.step) continue;
            this.position -= this.step;
            const v = Math.max(-1, Math.min(1, this.sum / this.count));
            this.sum = 0; this.count = 0;
            this.out[this.filled++] = v * 32767;
            if (this.filled === this.out.length) {
                this.port.postMessage(this.out.slice().buffer);
                this.filled = 0;
            }
        }
        return true;
    }
}
registerProcessor("pcm-16k", Pcm16k);
`;

function errorKind(err: unknown): RecorderError {
    const name = err instanceof DOMException ? err.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") return "blocked";
    if (name === "NotFoundError" || name === "OverconstrainedError") return "no-device";
    return "failed";
}

type Listener = () => void;

class Recorder {
    private state: RecorderState = IDLE;
    private levels: readonly number[] = SILENT_LEVELS;
    private listeners = new Set<Listener>();
    private levelListeners = new Set<Listener>();

    private media: MediaRecorder | null = null;
    private stream: MediaStream | null = null;
    private audio: AudioContext | null = null;
    private socket: WebSocket | null = null;
    private timer: ReturnType<typeof setInterval> | null = null;
    private chunks: Blob[] = [];
    private startedAt = 0;

    /** Called when the recording ends by itself, e.g. the microphone was unplugged. */
    onInterrupted: (() => void) | null = null;

    subscribe = (listener: Listener): (() => void) => {
        this.listeners.add(listener);
        return () => this.listeners.delete(listener);
    };
    getState = (): RecorderState => this.state;
    getServerState = (): RecorderState => IDLE;

    // Levels change many times a second, so only the meter listens to them
    subscribeLevels = (listener: Listener): (() => void) => {
        this.levelListeners.add(listener);
        return () => this.levelListeners.delete(listener);
    };
    getLevels = (): readonly number[] => this.levels;
    getServerLevels = (): readonly number[] => SILENT_LEVELS;

    private set(update: Partial<RecorderState>): void {
        this.state = { ...this.state, ...update };
        this.listeners.forEach((l) => l());
    }

    private setLevels(levels: readonly number[]): void {
        this.levels = levels;
        this.levelListeners.forEach((l) => l());
    }

    async start({ deviceId, language, live }: StartOptions): Promise<void> {
        if (this.state.status !== "idle") return;
        if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
            this.set({ error: "unsupported" }); // browsers offer the microphone only on https and localhost
            return;
        }
        this.set({ ...IDLE, status: "starting" });
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    noiseSuppression: true,
                    echoCancellation: true,
                    autoGainControl: true,
                    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
                },
            });
            this.audio = new AudioContext();
            const source = this.audio.createMediaStreamSource(this.stream);
            this.startMeter(source);

            // The server re-encodes everything to 16 kHz mono WAV, so any container the browser offers is fine
            const mimeType = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"].find((type) =>
                MediaRecorder.isTypeSupported(type),
            );
            this.media = new MediaRecorder(this.stream, mimeType ? { mimeType } : undefined);
            this.chunks = [];
            this.media.ondataavailable = (e) => {
                if (e.data.size > 0) this.chunks.push(e.data);
            };
            this.stream.getAudioTracks()[0].onended = () => this.onInterrupted?.();
            this.media.start(250);
            this.startedAt = Date.now();
            this.set({ status: "recording" });
            if (live) this.startLive(source, language);
        } catch (err) {
            this.release();
            this.set({ ...IDLE, error: errorKind(err) });
        }
    }

    private startMeter(source: AudioNode): void {
        const analyser = source.context.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);
        const bins = new Uint8Array(analyser.frequencyBinCount);
        this.timer = setInterval(() => {
            analyser.getByteFrequencyData(bins);
            const average = bins.reduce((a, b) => a + b, 0) / bins.length / 255;
            this.setLevels([...this.levels.slice(1), average]);
            const duration = Math.floor((Date.now() - this.startedAt) / 1000);
            if (this.state.status === "recording" && duration !== this.state.duration) this.set({ duration });
        }, LEVEL_INTERVAL_MS);
    }

    /** Live text is an extra: whatever goes wrong here, the recording goes on. */
    private startLive(source: AudioNode, language: Language): void {
        const setLive = (update: Partial<RecorderState["live"]>) =>
            this.set({ live: { ...this.state.live, ...update } });
        setLive({ ...NO_LIVE, status: "connecting" });

        const socket = new WebSocket(liveTranscriptionUrl(language));
        this.socket = socket;
        const early: ArrayBuffer[] = []; // spoken before the connection was ready
        socket.onopen = () => {
            early.forEach((chunk) => socket.send(chunk));
            early.length = 0;
        };
        socket.onmessage = (e: MessageEvent<string>) => {
            if (this.socket !== socket) return;
            const message = JSON.parse(e.data) as { type: string; committed?: string; partial?: string; message?: string };
            if (message.type === "text") {
                setLive({
                    status: "on",
                    committed: this.state.live.committed + (message.committed ?? ""),
                    partial: message.partial ?? "",
                });
            } else if (message.type === "error") {
                setLive({ status: "error", message: message.message ?? "" });
            }
        };
        socket.onclose = () => {
            if (this.socket === socket && this.state.live.status !== "error") setLive({ status: "error", message: "" });
        };

        const context = source.context as AudioContext;
        const workletUrl = URL.createObjectURL(new Blob([PCM_WORKLET], { type: "text/javascript" }));
        context.audioWorklet
            .addModule(workletUrl)
            .then(() => {
                const node = new AudioWorkletNode(context, "pcm-16k", { numberOfOutputs: 0 });
                node.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
                    if (socket.readyState === WebSocket.OPEN) socket.send(e.data);
                    else if (socket.readyState === WebSocket.CONNECTING) early.push(e.data);
                };
                source.connect(node);
            })
            .catch(() => setLive({ status: "error", message: "" }))
            .finally(() => URL.revokeObjectURL(workletUrl));
    }

    private release(): void {
        if (this.timer) clearInterval(this.timer);
        this.timer = null;
        const socket = this.socket;
        this.socket = null; // before close(), so that onclose is not reported as an error
        socket?.close();
        const track = this.stream?.getAudioTracks()[0];
        if (track) track.onended = null;
        this.stream?.getTracks().forEach((t) => t.stop());
        this.stream = null;
        this.audio?.close().catch(() => undefined);
        this.audio = null;
        this.media = null;
        this.setLevels(SILENT_LEVELS);
    }

    /** Ends the recording and returns the audio, or null when nothing was being recorded. */
    async stop(): Promise<Blob | null> {
        const media = this.media;
        if (this.state.status !== "recording" || !media) return null;
        this.set({ status: "saving" });
        if (media.state !== "inactive") {
            await new Promise<void>((resolve) => {
                media.onstop = () => resolve();
                media.stop();
            });
        }
        const type = media.mimeType || "audio/webm";
        this.release();
        return this.recordedAudio(type);
    }

    private recordedAudio(type?: string): Blob {
        return new Blob(this.chunks, { type: type ?? this.chunks[0]?.type ?? "audio/webm" });
    }

    /** The audio of a recording whose saving failed. */
    unsavedAudio(): Blob | null {
        return this.state.status === "unsaved" ? this.recordedAudio() : null;
    }

    markSaving(): void {
        this.set({ status: "saving" });
    }

    markUnsaved(): void {
        this.set({ status: "unsaved" });
    }

    /** Back to the start: after saving, or to throw the recording away. */
    reset(): void {
        if (this.media) {
            this.media.ondataavailable = null;
            if (this.media.state !== "inactive") this.media.stop();
        }
        this.release();
        this.chunks = [];
        this.set(IDLE);
    }
}

export const recorder = new Recorder();
