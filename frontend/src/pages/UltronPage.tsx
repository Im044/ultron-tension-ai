import { Fragment, useCallback, useEffect, useRef, useState } from 'react';
import type React from 'react';
import { useNavigate } from 'react-router';
import { ChevronDown, Download, HelpCircle, History, LayoutDashboard, MessageSquare, Mic, MicOff, Plug, Plus, RotateCcw, Search, Send, Settings2, Sparkles, Square, Trash2, Volume2, VolumeX, X } from 'lucide-react';
import { authHeaders, synthesizeSpeech, transcribeAudio } from '../lib/api';
import { drawSphere, fire, makeMesh } from '../lib/neuralSphere';
import {
  ASSISTANT_MODES,
  deleteSavedChat,
  exportChatJson,
  exportChatMarkdown,
  loadSavedChats,
  upsertSavedChat,
  type AssistantModeId,
  type SavedChat,
} from '../nyxelra/chatHistory';
import { TensionCanvas, type QualityTier } from '../tension/TensionCanvas';
import { getCircadianPreset, WEATHER_PRESETS, type WeatherPresetId } from '../tension/weather';

/**
 * Ultron voice mode — a holographic HUD around a reactive core.
 * Loop: listen (browser VAD) -> transcribe -> stream reply (OmniRoute cloud
 * combo, local model as backup) -> speak sentence by sentence -> listen.
 * Rings are SVG rotated by CSS (GPU, crisp at any DPI); only the voice
 * spectrum + core glow are drawn on a small canvas.
 */

type Phase = 'idle' | 'listening' | 'thinking' | 'speaking';
type Line = { role: 'user' | 'ultron' | 'system'; text: string; meta?: string };

const ACCENTS = {
  ultron: { label: 'Ultron red', c: '#ff2a1f' },
  neon: { label: 'Neon blue', c: '#2f9bff' },
  arc: { label: 'Arc cyan', c: '#3ee6ff' },
  crimson: { label: 'Crimson', c: '#ff4d5e' },
  gold: { label: 'Gold', c: '#ffc247' },
  emerald: { label: 'Emerald', c: '#3dffa8' },
  violet: { label: 'Violet', c: '#b388ff' },
} as const;
type Accent = keyof typeof ACCENTS;

const KOKORO_VOICES = [
  ['bm_george', 'George — British male'],
  ['bm_lewis', 'Lewis — British male'],
  ['bf_emma', 'Emma — British female'],
  ['bf_isabella', 'Isabella — British female'],
  ['am_adam', 'Adam — American male'],
  ['am_michael', 'Michael — American male'],
  ['af_heart', 'Heart — American female'],
  ['af_bella', 'Bella — American female'],
] as const;

type Settings = {
  accent: Accent;
  ears: 'browser' | 'whisper'; // browser = Edge/Chrome cloud recognition, live + fast
  lang: 'en-IN' | 'en-GB' | 'en-US' | 'hi-IN';
  engine: 'ultron' | 'browser' | 'kokoro';
  browserVoice: string; // '' = best British voice available
  kokoroVoice: string;
  rate: number;
  model: string;
  replyStyle: 'short' | 'detailed';
  callMe: string;
  creator: string; // used only on this PC, never sent to the cloud model
  wakeWord: boolean;
  sensitivity: number; // 1 (noisy room) .. 5 (quiet room)
  pauseMs: number; // silence that ends your sentence
  bargeIn: boolean; // talking while Nyxelra speaks interrupts it
  assistantMode: AssistantModeId;
  temperature: number;
  customSystemPrompt: string;
  soundEnabled: boolean;
};

const DEFAULTS: Settings = {
  accent: 'ultron',
  ears: 'browser',
  lang: 'en-IN',
  engine: 'ultron',
  browserVoice: '',
  kokoroVoice: 'bm_george',
  rate: 1.05,
  model: 'ultron-free',
  replyStyle: 'short',
  callMe: 'sir',
  creator: '',
  wakeWord: false,
  sensitivity: 3,
  pauseMs: 1600,
  bargeIn: true,
  assistantMode: 'general',
  temperature: 0.6,
  customSystemPrompt: '',
  soundEnabled: true,
};

const LOCAL_MODEL = 'qwen3.5:2b';
const FALLBACK_LOCAL_MODELS = ['qwen3.5:2b', 'qwen2.5-coder:3b', 'qwen2.5:latest', 'qwen3:0.6b'] as const;

type HybridMode = 'hybrid' | 'cloud_first' | 'local_only';
type HybridProvider = {
  id: string;
  name: string;
  configured: boolean;
  free_signup_url: string;
  model: string;
  healthy: boolean;
  last_latency_ms: number | null;
  cooldown_s: number;
};
type HybridLastServed = {
  provider: string;
  model: string;
  label: string;
  latency_ms: number;
  at: number;
};
type HybridStatus = {
  mode: HybridMode;
  local_model: string;
  privacy_local: boolean;
  zero_key_cloud: boolean;
  custom_base_url: string;
  custom_model: string;
  ollama_models: string[];
  providers: HybridProvider[];
  last_served: HybridLastServed | null;
};
type HybridTestResult = {
  ok: boolean;
  provider: string;
  model: string;
  latency_ms: number | null;
  error: string | null;
};

type PluginKind = 'openai_bot' | 'a2a_bot' | 'webhook_bot' | 'mcp_server' | 'builtin_agent';
type PluginItem = {
  id: string;
  name: string;
  kind: PluginKind;
  description?: string;
  enabled: boolean;
  has_secret?: boolean;
  base_url?: string;
  model?: string;
  system_prompt?: string;
  url?: string;
  command?: string;
  args?: string[];
  agent?: string;
  engine?: string;
  builtin_template?: boolean;
};
type PluginTestResult = {
  ok: boolean;
  latency_ms: number;
  detail: string;
  discovered_tools?: string[];
};

const FALLBACK_PROVIDERS: HybridProvider[] = [
  { id: 'groq', name: 'Groq', configured: false, free_signup_url: 'https://console.groq.com/keys', model: 'llama-3.3-70b-versatile', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'gemini', name: 'Google Gemini', configured: false, free_signup_url: 'https://aistudio.google.com/apikey', model: 'gemini-2.5-flash', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'cerebras', name: 'Cerebras', configured: false, free_signup_url: 'https://cloud.cerebras.ai/', model: 'llama-3.3-70b', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'openrouter', name: 'OpenRouter', configured: false, free_signup_url: 'https://openrouter.ai/keys', model: 'meta-llama/llama-3.3-70b-instruct:free', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'nvidia', name: 'NVIDIA NIM', configured: false, free_signup_url: 'https://build.nvidia.com/', model: 'meta/llama-3.3-70b-instruct', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'mistral', name: 'Mistral', configured: false, free_signup_url: 'https://console.mistral.ai/api-keys', model: 'mistral-small-latest', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'custom', name: 'Custom OpenAI-Compatible', configured: false, free_signup_url: '', model: '', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'omniroute', name: 'OmniRoute', configured: false, free_signup_url: 'http://127.0.0.1:20128', model: 'ultron-free', healthy: false, last_latency_ms: null, cooldown_s: 0 },
  { id: 'pollinations', name: 'Pollinations (Zero-Key)', configured: true, free_signup_url: 'https://text.pollinations.ai/', model: 'openai', healthy: true, last_latency_ms: null, cooldown_s: 0 },
];

const NO_KEY_PROVIDERS = new Set(['omniroute', 'pollinations']);

const PLUGIN_KIND_LABELS: Record<PluginKind, string> = {
  openai_bot: 'OpenAI-Compatible Bot',
  a2a_bot: 'A2A Agent',
  webhook_bot: 'Webhook Bot',
  mcp_server: 'MCP Server',
  builtin_agent: 'Built-in Agent',
};
const ONSET_MS = 120;
const MAX_UTTERANCE_MS = 20000;
const IDLE_RECORDER_RESET_MS = 12000;
const HISTORY_LIMIT = 12;
const FOLLOW_UP_MS = 30000; // wake word needed again after 30 s of quiet
// Saying just one of these while Ultron talks stops it, with no reply.
const STOP_WORDS = /^\s*(ok(ay)?\s+)?((ultron|ultron)\s+)?(stop|wait|hold on|enough|shut up|quiet|ruko|bas|chup)\b[\s.!,]*(ultron|ultron|please)?[\s.!]*$/i;
const THRESHOLDS = [0.035, 0.026, 0.018, 0.012, 0.008];

function loadSettings(): Settings {
  try {
    const saved = JSON.parse(localStorage.getItem('ultron.settings') || '{}');
    // Ultron -> Ultron: move old saved settings onto Ultron's voice and colour once.
    if (saved.ultron !== 2) Object.assign(saved, { ultron: 2, engine: 'ultron', accent: 'ultron' });
    return { ...DEFAULTS, ...saved };
  } catch {
    return DEFAULTS;
  }
}

function systemPrompt(s: Settings): string {
  const length =
    s.replyStyle === 'short'
      ? 'Reply in one to three short spoken sentences.'
      : 'Reply thoroughly but conversationally, in short spoken sentences.';
  const language =
    s.lang === 'hi-IN'
      ? 'Reply in simple Hindi written in Latin letters (Hinglish).'
      : 'Always reply in English, even if the user mixes in Hindi words.';
  const modeHint = ASSISTANT_MODES.find((m) => m.id === (s.assistantMode || 'general'))?.promptHint ?? '';
  const extra = s.customSystemPrompt?.trim() ? ` ${s.customSystemPrompt.trim()}` : '';
  return (
    'Your name is Nyxelra: a calm, confident, precise and highly capable personal AI assistant. ' +
    'Never call yourself Nemotron, Qwen, Gemma, Ultron or any model name, and never mention NVIDIA, Google or who trained you. ' +
    'If asked who you are or who made you, say: I am Nyxelra, your personal Artificial Intelligence assistant. ' +
    'Speech-to-text can mishear; if a request looks garbled, briefly ask the user to repeat it. ' +
    `${language} ${length} ${modeHint}${extra} ` +
    (s.callMe ? `Address the user as "${s.callMe}" occasionally. ` : '') +
    `The current time is ${new Date().toLocaleString()}.`
  );
}

function cleanForSpeech(text: string, creator = ''): string {
  const by = creator ? `created by ${creator}` : 'created by my creator';
  return text
    .replace(/<think>[\s\S]*?(<\/think>|$)/g, '')
    .replace(/\b(a |an )?(large )?language model (called |named )?Nemotron\b/gi, 'Nyxelra')
    .replace(/\bNemotron\b/gi, 'Nyxelra')
    .replace(/\b(a |an )?(large )?language model\b/gi, 'an Artificial Intelligence')
    .replace(/\b(trained|created|made|developed|built) by (the )?(researchers |team )?(from |at )?NVIDIA( researchers| team)?/gi, by)
    .replace(/\b(created |made |built )?by (your|my|the user's) creator\b/gi, by)
    .replace(/\bbuilt on (Ultron|Nyxelra)\b/gi, by)
    .replace(/[*_#`>~]/g, '')
    .replace(/\[(.*?)\]\(.*?\)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

/** Yields content deltas (and the serving model) from an OpenAI-style SSE stream. */
async function* streamTokens(url: string, body: object, signal: AbortSignal, headers: HeadersInit = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`${url} → ${res.status}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const data = line.slice(6).trim();
      if (data === '[DONE]') return;
      try {
        const j = JSON.parse(data);
        if (j.error) throw new Error(j.error.message || 'stream error');
        const delta = j.choices?.[0]?.delta?.content;
        if (delta) yield { delta: delta as string, model: (j.model as string) || '' };
      } catch (e) {
        if (e instanceof SyntaxError) continue;
        throw e;
      }
    }
  }
}

/** Ultron's voice from the local server (deep neural voice + metallic effect). */
async function ultronSpeech(text: string, signal?: AbortSignal): Promise<Blob> {
  const r = await fetch('/v1/ultron/speak', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ text: text.slice(0, 1500) }),
    signal,
  });
  if (!r.ok) throw new Error(`voice ${r.status}`);
  return r.blob();
}

function pickBrowserVoice(name: string): SpeechSynthesisVoice | undefined {
  const voices = speechSynthesis.getVoices();
  if (name) return voices.find((v) => v.name === name);
  // Edge ships natural neural voices; prefer a British male, then any en-GB.
  return (
    voices.find((v) => /Ryan.*Natural|Thomas.*Natural/i.test(v.name)) ||
    voices.find((v) => /en-GB/i.test(v.lang) && /Natural/i.test(v.name)) ||
    voices.find((v) => /George|Ryan/i.test(v.name)) ||
    voices.find((v) => /en-GB/i.test(v.lang)) ||
    voices.find((v) => /^en/i.test(v.lang))
  );
}

export function UltronPage() {
  const navigate = useNavigate();
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const [showSettings, setShowSettings] = useState(false);
  const [showPlugins, setShowPlugins] = useState(false);
  const [hybridStatus, setHybridStatus] = useState<HybridStatus | null>(null);
  const hybridStatusRef = useRef<HybridStatus | null>(null);
  hybridStatusRef.current = hybridStatus;
  const lastDirectServeAtRef = useRef(0);
  const [keyDrafts, setKeyDrafts] = useState<Record<string, string>>({});
  const [customBaseUrl, setCustomBaseUrl] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [providerBusy, setProviderBusy] = useState<Record<string, boolean>>({});
  const [providerFeedback, setProviderFeedback] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [hybridError, setHybridError] = useState('');

  const [plugins, setPlugins] = useState<PluginItem[]>([]);
  const [templates, setTemplates] = useState<PluginItem[]>([]);
  const [pluginBusy, setPluginBusy] = useState<Record<string, boolean>>({});
  const [pluginTests, setPluginTests] = useState<Record<string, PluginTestResult>>({});
  const [pluginError, setPluginError] = useState('');
  const [newPlugin, setNewPlugin] = useState({
    id: '',
    name: '',
    kind: 'openai_bot' as PluginKind,
    description: '',
    base_url: '',
    model: '',
    url: '',
    command: '',
    argsText: '',
    agent: 'deep_research',
    system_prompt: '',
    secret: '',
  });
  type Action = { ts: number; channel: string; tool: string; args: string; result: string };
  const [actions, setActions] = useState<Action[] | null>(null);
  const openActions = useCallback(() => {
    setActions([]);
    fetch('/v1/ultron/actions?limit=150', { headers: authHeaders() })
      .then((r) => (r.ok ? r.json() : { actions: [] }))
      .then((d) => setActions(d.actions))
      .catch(() => setActions([]));
  }, []);

  const [phase, setPhase] = useState<Phase>('idle');
  const [log, setLog] = useState<Line[]>([]);
  const [draft, setDraft] = useState('');
  const [stats, setStats] = useState({ firstWord: 0, served: '—' });
  const [apps, setApps] = useState<Array<{ app: string; minutes: number }>>([]);
  type Finding = { severity: string; title: string; target: string; detail: string };
  type Bounty = { active: string | null; in_scope?: string[]; counts?: Record<string, number>; findings?: Finding[] };
  const [bounty, setBounty] = useState<Bounty>({ active: null });

  // Active bug-bounty session + findings, refreshed often (they grow during recon).
  useEffect(() => {
    const load = () =>
      fetch('/v1/ultron/bugbounty', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => d && setBounty(d))
        .catch(() => undefined);
    load();
    const id = setInterval(load, 15000);
    return () => clearInterval(id);
  }, []);

  // Today's top apps from the local tracker, refreshed each minute.
  useEffect(() => {
    const load = () =>
      fetch('/v1/ultron/apps', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => d && setApps(d.apps.slice(0, 3)))
        .catch(() => undefined);
    load();
    const id = setInterval(load, 60000);
    return () => clearInterval(id);
  }, []);
  const [now, setNow] = useState(() => new Date());
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const logRef = useRef<HTMLDivElement>(null);
  const phaseRef = useRef<Phase>('idle');
  const levelRef = useRef(0);

  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const outAnalyserRef = useRef<AnalyserNode | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const vadRef = useRef({ floor: 0.01, aboveSince: 0, belowSince: 0, speech: false, speechStart: 0, recStart: 0 });

  const abortRef = useRef<AbortController | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  const historyRef = useRef<Array<{ role: string; content: string }>>([]);
  const runIdRef = useRef(0);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const recogRef = useRef<any>(null);
  const heardRef = useRef<(said: string) => void>(() => {});
  const awakeRef = useRef(0); // follow-ups skip the wake word until this time
  const spokenRef = useRef(''); // reply currently being spoken (echo filter)
  const spokeAtRef = useRef(0); // when Ultron last finished speaking
  const netErrRef = useRef(0); // consecutive "network" errors from the recognizer
  const bargeRef = useRef<() => void>(() => {}); // stop speaking + listen (set below)
  const [awakeUntil, setAwakeUntil] = useState(0);
  const [heardLive, setHeardLive] = useState('');

  const update = useCallback(
    (patch: Partial<Settings>) =>
      setSettings((s) => {
        const next = { ...s, ...patch };
        try {
          localStorage.setItem('ultron.settings', JSON.stringify(next));
        } catch {
          /* private mode: settings just don't persist */
        }
        return next;
      }),
    [],
  );

  const applyHybridStatus = useCallback(
    (data: HybridStatus, syncCustomInputs = false) => {
      hybridStatusRef.current = data;
      setHybridStatus(data);
      if (syncCustomInputs) {
        setCustomBaseUrl(data.custom_base_url || '');
        setCustomModel(data.custom_model || '');
      }
      const targetModel = data.mode === 'local_only' ? data.local_model || LOCAL_MODEL : 'ultron-free';
      if (settingsRef.current.model !== targetModel) {
        update({ model: targetModel });
      }
    },
    [update],
  );

  const refreshHybridStatus = useCallback(
    async (syncCustomInputs = false) => {
      try {
        const r = await fetch('/v1/ultron/hybrid', { headers: authHeaders() });
        if (!r.ok) return;
        const d = (await r.json()) as HybridStatus;
        applyHybridStatus(d, syncCustomInputs);
      } catch {
        /* ignore transient poll error */
      }
    },
    [applyHybridStatus],
  );

  const saveHybridConfig = useCallback(
    async (payload: Record<string, unknown>, syncCustomInputs = false) => {
      setHybridError('');
      try {
        const r = await fetch('/v1/ultron/hybrid', {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(payload),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error((d as { detail?: string }).detail || `HTTP ${r.status}`);
        applyHybridStatus(d as HybridStatus, syncCustomInputs);
        return d as HybridStatus;
      } catch (e) {
        setHybridError((e as Error).message);
        return null;
      }
    },
    [applyHybridStatus],
  );

  const testHybridProvider = useCallback(
    async (providerId: string) => {
      setProviderBusy((b) => ({ ...b, [providerId]: true }));
      setProviderFeedback((f) => {
        const next = { ...f };
        delete next[providerId];
        return next;
      });
      try {
        const r = await fetch('/v1/ultron/hybrid/test', {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ provider: providerId }),
        });
        const d = (await r.json().catch(() => ({}))) as Partial<HybridTestResult> & { detail?: string };
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        const text = d.ok
          ? `Connected${d.latency_ms != null ? ` · ${d.latency_ms} ms` : ''}${d.model ? ` (${d.model})` : ''}`
          : d.error || 'Connection failed';
        setProviderFeedback((f) => ({ ...f, [providerId]: { ok: Boolean(d.ok), text } }));
        void refreshHybridStatus();
      } catch (e) {
        setProviderFeedback((f) => ({ ...f, [providerId]: { ok: false, text: (e as Error).message } }));
      } finally {
        setProviderBusy((b) => ({ ...b, [providerId]: false }));
      }
    },
    [refreshHybridStatus],
  );

  const refreshPlugins = useCallback(async () => {
    try {
      const r = await fetch('/v1/ultron/plugins', { headers: authHeaders() });
      if (!r.ok) return;
      const d = (await r.json()) as { plugins?: PluginItem[]; templates?: PluginItem[] };
      setPlugins(Array.isArray(d.plugins) ? d.plugins : []);
      setTemplates(Array.isArray(d.templates) ? d.templates : []);
    } catch {
      /* ignore */
    }
  }, []);

  const openSettings = useCallback(() => {
    setShowSettings(true);
    setHybridError('');
    void refreshHybridStatus(true);
  }, [refreshHybridStatus]);

  const openPlugins = useCallback(() => {
    setShowPlugins(true);
    setPluginError('');
    void refreshPlugins();
  }, [refreshPlugins]);

  useEffect(() => {
    void refreshHybridStatus(true);
    void refreshPlugins();
  }, [refreshHybridStatus, refreshPlugins]);

  const go = useCallback((p: Phase) => {
    phaseRef.current = p;
    setPhase(p);
  }, []);

  const say = useCallback((line: Line) => setLog((l) => [...l.slice(-60), line]), []);

  // ---------------------------------------------------------------- recording
  const startRecorder = useCallback(() => {
    const stream = streamRef.current;
    if (!stream) return;
    const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : '';
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    chunksRef.current = [];
    rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
    rec.start();
    recorderRef.current = rec;
    Object.assign(vadRef.current, { speech: false, aboveSince: 0, belowSince: 0, recStart: performance.now() });
  }, []);

  const stopRecorder = useCallback(
    () =>
      new Promise<Blob | null>((resolve) => {
        recogRef.current?.abort();
        recogRef.current = null;
        const rec = recorderRef.current;
        recorderRef.current = null;
        if (!rec || rec.state === 'inactive') return resolve(null);
        rec.onstop = () => resolve(new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' }));
        rec.stop();
      }),
    [],
  );

  /**
   * True when *heard* is most likely Ultron's own voice coming back through
   * the mic: it overlaps the reply being spoken (or just spoken).
   * ponytail: word-overlap heuristic; headphones avoid echo entirely.
   */
  const isEcho = useCallback((heard: string): boolean => {
    const recent = phaseRef.current === 'speaking' || phaseRef.current === 'thinking' || Date.now() - spokeAtRef.current < 1500;
    if (!recent) return false;
    // After Ultron stops, a short answer like "send"/"cancel" is the user,
    // even though the draft read-back contains those words.
    if (phaseRef.current === 'listening' && /^\s*(send|yes|yeah|ok|cancel|no|nope|haan|nahi|stop)\b/i.test(heard)) return false;
    const reply: string[] = spokenRef.current.toLowerCase().match(/[a-z0-9']+/g) ?? [];
    const all: string[] = heard.toLowerCase().match(/[a-z0-9']+/g) ?? [];
    // Ignore little words ("the", "to", "it") that match any reply.
    const words = all.filter((w) => w.length > 3);
    if (!words.length) return all.length > 0 && all.every((w) => reply.includes(w));
    if (!reply.length) return false;
    // Loose match: recognizers mishear our own voice ("Draft saved" -> "Draft
    // safe"), so a word counts if a reply word shares its first 4 letters.
    const inReply = (w: string) => reply.some((r) => r === w || (w.length >= 4 && r.startsWith(w.slice(0, 4))));
    return words.filter(inReply).length / words.length >= 0.5;
  }, []);

  /**
   * Cut Ultron's own words out of what was heard, keeping the user's. isEcho
   * judges the whole utterance, so when you talk over the tail of a reply the
   * mix ("…I said bug bounty. Could you please repeat the request…") slips
   * through. Any run of 3+ words that also runs in the reply is echo.
   */
  const stripEcho = useCallback((heard: string): string => {
    const recent = phaseRef.current === 'speaking' || phaseRef.current === 'thinking' || Date.now() - spokeAtRef.current < 4000;
    if (!recent) return heard;
    const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9']/g, '');
    const reply = (spokenRef.current.match(/\S+/g) ?? []).map(norm).filter(Boolean);
    const toks = heard.match(/\S+/g) ?? [];
    const words = toks.map(norm);
    const same = (a: string, b: string) => a === b || (a.length >= 4 && b.startsWith(a.slice(0, 4)));
    const cut = new Array(toks.length).fill(false);
    for (let i = 0; i < toks.length; i++) {
      for (let j = 0; j < reply.length; j++) {
        let k = 0;
        while (i + k < toks.length && j + k < reply.length && same(words[i + k], reply[j + k])) k++;
        if (k >= 3) for (let n = i; n < i + k; n++) cut[n] = true;
      }
    }
    return toks.filter((_, n) => !cut[n]).join(' ');
  }, []);

  /**
   * Always-on browser speech recognition (Edge: Azure, Chrome: Google): one
   * continuous session for as long as the mic is on, also while Ultron talks.
   * Words accumulate until you pause for `pauseMs`, so a short breath mid-
   * sentence doesn't cut you off. Returns false when unsupported (→ Whisper).
   */
  const startRecognition = useCallback((): boolean => {
    if (recogRef.current) return true; // already listening
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const w = window as any;
    const SR = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (!SR) return false;
    const r = new SR();
    r.lang = settingsRef.current.lang;
    r.interimResults = true;
    r.continuous = true;
    let final = '';
    let interim = '';
    let failed = false;
    let retryMs = 0;
    let timer: number | undefined;
    const commit = () => {
      timer = undefined;
      const said = stripEcho(`${final} ${interim}`.replace(/\s+/g, ' ').trim());
      final = '';
      interim = '';
      setHeardLive('');
      if (said && !isEcho(said)) heardRef.current(said);
    };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    r.onresult = (e: any) => {
      interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript;
        if (e.results[i].isFinal) final += ` ${t}`;
        else interim += t;
      }
      const live = `${final} ${interim}`.replace(/\s+/g, ' ').trim();
      if (isEcho(live)) {
        final = '';
        interim = '';
        return;
      }
      netErrRef.current = 0;
      setHeardLive(live);
      // Barge-in: stop Ultron the moment you start talking over it, not after
      // your sentence ends. Two words (or "stop"/"wait") so a cough doesn't.
      const p = phaseRef.current;
      if ((p === 'speaking' || p === 'thinking') && settingsRef.current.bargeIn) {
        if (live.split(' ').length >= 2 || STOP_WORDS.test(live)) bargeRef.current();
      }
      window.clearTimeout(timer);
      timer = window.setTimeout(commit, settingsRef.current.pauseMs);
    };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    r.onerror = (e: any) => {
      console.warn('[ultron] speech recognition error:', e.error, e.message);
      if (!['no-speech', 'aborted'].includes(e.error)) {
        setLog((l) => [...l, { role: 'system', text: `Speech recognition: ${e.error}${e.message ? ` (${e.message})` : ''}` }]);
      }
      if (e.error === 'network' && ++netErrRef.current < 3) {
        retryMs = 1000; // internet blip: retry the browser recognizer first
        return;
      }
      if (['not-allowed', 'service-not-allowed', 'network', 'language-not-supported'].includes(e.error)) {
        failed = true;
        setLog((l) => [...l, { role: 'system', text: `Browser speech recognition unavailable (${e.error}); using local Whisper.` }]);
        setSettings((s) => ({ ...s, ears: 'whisper' }));
        settingsRef.current = { ...settingsRef.current, ears: 'whisper' };
      }
    };
    r.onend = () => {
      if (recogRef.current === r) recogRef.current = null;
      if (!streamRef.current) {
        window.clearTimeout(timer);
        setHeardLive('');
        return;
      }
      if (failed) {
        if (phaseRef.current === 'listening') startRecorder();
        return;
      }
      // Browsers end even "continuous" sessions now and then: restart right
      // away. Words already heard stay pending; the pause timer still fires.
      window.setTimeout(() => startRecognitionRef.current(), retryMs);
      retryMs = 0;
    };
    r.onstart = () => console.info('[ultron] speech recognition listening', r.lang);
    try {
      r.start();
    } catch (e) {
      console.warn('[ultron] speech recognition failed to start:', e);
      return false;
    }
    recogRef.current = r;
    return true;
  }, [isEcho, stripEcho, startRecorder]);
  const startRecognitionRef = useRef(startRecognition);
  startRecognitionRef.current = startRecognition;

  /** Back to listening if the mic is live, else standby. */
  const resume = useCallback(() => {
    if (!streamRef.current) return go('idle');
    go('listening');
    if (settingsRef.current.ears === 'whisper' || !startRecognition()) startRecorder();
  }, [go, startRecognition, startRecorder]);

  // ----------------------------------------------------------------- speaking
  const playKokoro = useCallback(async (blob: Blob, runId: number) => {
    const ctx = ctxRef.current ?? new AudioContext();
    ctxRef.current = ctx;
    if (!outAnalyserRef.current) {
      const out = ctx.createAnalyser();
      out.fftSize = 1024;
      out.connect(ctx.destination);
      outAnalyserRef.current = out;
    }
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    if (runId !== runIdRef.current) return;
    await new Promise<void>((resolve) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(outAnalyserRef.current!);
      src.onended = () => resolve();
      sourceRef.current = src;
      src.start();
    });
    sourceRef.current = null;
  }, []);

  const playBrowser = useCallback(
    (text: string, runId: number) =>
      new Promise<void>((resolve) => {
        if (runId !== runIdRef.current) return resolve();
        const u = new SpeechSynthesisUtterance(text);
        const s = settingsRef.current;
        const v = pickBrowserVoice(s.browserVoice);
        if (v) u.voice = v;
        u.rate = s.rate;
        u.onend = u.onerror = () => resolve();
        speechSynthesis.speak(u);
      }),
    [],
  );

  const interrupt = useCallback(() => {
    runIdRef.current++;
    spokeAtRef.current = Date.now(); // keep filtering echo of the cut-off reply
    abortRef.current?.abort();
    abortRef.current = null;
    speechSynthesis.cancel();
    try {
      sourceRef.current?.stop();
    } catch {
      /* already stopped */
    }
    sourceRef.current = null;
  }, []);

  // ------------------------------------------------------------- conversation
  const respond = useCallback(
    async (text: string) => {
      const runId = ++runIdRef.current;
      const abort = new AbortController();
      abortRef.current = abort;
      const s = settingsRef.current;
      const t0 = performance.now();
      go('thinking');
      say({ role: 'user', text });

      historyRef.current.push({ role: 'user', content: text });
      const messages = [{ role: 'system', content: systemPrompt(s) }, ...historyRef.current.slice(-HISTORY_LIMIT)];

      // Sentences are voiced as soon as they complete, in order, so speech
      // starts long before the whole reply has been generated.
      let playing: Promise<void> = Promise.resolve();
      const speak = (sentence: string) => {
        if (!settingsRef.current.soundEnabled) return;
        const clean = cleanForSpeech(sentence, s.creator);
        if (!/[a-z0-9]/i.test(clean)) return;
        const audio =
          s.engine === 'kokoro'
            ? synthesizeSpeech(clean, { voiceId: s.kokoroVoice, speed: s.rate, signal: abort.signal }).catch(() => null)
            : s.engine === 'ultron'
              ? ultronSpeech(clean, abort.signal).catch(() => null)
              : null;
        playing = playing.then(async () => {
          if (runId !== runIdRef.current) return;
          const blob = await audio;
          if (runId !== runIdRef.current) return;
          if (phaseRef.current !== 'speaking') {
            setStats((st) => ({ ...st, firstWord: performance.now() - t0 }));
            go('speaking');
          }
          if (s.engine !== 'browser' && blob) await playKokoro(blob, runId);
          else await playBrowser(clean, runId);
        });
      };

      const hs = hybridStatusRef.current;
      const useLocalOnly = hs?.mode === 'local_only' || s.model !== 'ultron-free';
      const localModel = hs?.local_model || (s.model !== 'ultron-free' ? s.model : LOCAL_MODEL);
      const body = { model: useLocalOnly ? localModel : s.model, messages, temperature: s.temperature ?? 0.6, max_tokens: s.replyStyle === 'short' ? 300 : 900 };
      const routes: Array<[string, object, HeadersInit]> =
        useLocalOnly
          ? [['/v1/chat/completions', body, authHeaders()]]
          : [
              // reasoning_effort none: Nemotron otherwise "thinks" silently first
              // (~1.7s vs 0.6s to first word); every combo model accepts it.
              ['/omni/v1/chat/completions', { ...body, reasoning_effort: 'none' }, {}],
              // ponytail: local fallback only if the cloud fails before the first token.
              ['/v1/chat/completions', { ...body, model: localModel }, authHeaders()],
            ];

      let full = '';
      let pending = '';
      say({ role: 'ultron', text: '' });
      // Show and voice text as it arrives, one finished sentence at a time.
      const feed = (delta: string) => {
        full += delta;
        pending += delta;
        const shown = cleanForSpeech(full, s.creator);
        spokenRef.current = shown;
        setLog((l) => [...l.slice(0, -1), { role: 'ultron', text: shown }]);
        let m: RegExpMatchArray | null;
        while ((m = pending.match(/^([\s\S]*?[.!?…])(\s+)/))) {
          speak(m[1]);
          pending = pending.slice(m[0].length);
        }
      };
      // The brain adds live data, Gmail, PC control, memory, hybrid cloud routing
      // and plugins, streamed so speech starts on the first sentence. If it fails
      // before answering, we fall back to plain streaming chat below.
      if (!useLocalOnly) {
        try {
          const r = await fetch('/v1/ultron/reply/stream', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ conversation_id: 'voice', messages }),
            signal: abort.signal,
          });
          if (!r.ok || !r.body) throw new Error(`brain ${r.status}`);
          setStats((st) => ({ ...st, served: 'Nyxelra · hybrid + tools' }));
          const reader = r.body.getReader();
          const dec = new TextDecoder();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            feed(dec.decode(value, { stream: true }));
          }
        } catch {
          if (runId !== runIdRef.current) return;
        }
      }
      for (const [idx, [url, req, headers]] of (full ? [] : routes).entries()) {
        try {
          for await (const { delta, model } of streamTokens(url, req, abort.signal, headers)) {
            if (!full) {
              lastDirectServeAtRef.current = Date.now() / 1000;
              setStats((st) => ({ ...st, served: model || (req as { model: string }).model }));
            }
            feed(delta);
          }
          break;
        } catch (e) {
          if (runId !== runIdRef.current) return;
          if (full) break; // never splice a reply from two models
          if (idx < routes.length - 1) {
            // Insert the notice above the (still empty) reply line that deltas fill.
            const note: Line = { role: 'system', text: `Cloud unavailable, using local model (${(e as Error).message}).` };
            setLog((l) => [...l.slice(0, -1), note, l[l.length - 1]]);
          }
        }
      }
      if (!full && runId === runIdRef.current) {
        setLog((l) => [...l.slice(0, -1), { role: 'system', text: 'No model answered. Check OmniRoute and Ollama.' }]);
      }
      speak(pending);
      await playing;

      if (runId !== runIdRef.current) return;
      // History goes back to the cloud, so store it without the creator's name.
      historyRef.current.push({ role: 'assistant', content: cleanForSpeech(full) });
      awakeRef.current = Date.now() + FOLLOW_UP_MS;
      spokeAtRef.current = Date.now();
      setAwakeUntil(awakeRef.current);
      abortRef.current = null;
      void refreshHybridStatus();
      resume();
    },
    [go, playBrowser, playKokoro, refreshHybridStatus, resume, say],
  );

  /** Speak a server event (fired reminder, morning brief) without asking the model. */
  const announce = useCallback(
    async (text: string) => {
      const runId = ++runIdRef.current;
      const s = settingsRef.current;
      const shown = cleanForSpeech(text, s.creator);
      say({ role: 'ultron', text: shown });
      spokenRef.current = shown;
      go('speaking');
      for (const part of shown.match(/[^.!?…]+[.!?…]*\s*/g) || [shown]) {
        if (runId !== runIdRef.current) return;
        if (s.engine !== 'browser') {
          const blob = await (s.engine === 'ultron'
            ? ultronSpeech(part)
            : synthesizeSpeech(part, { voiceId: s.kokoroVoice, speed: s.rate })).catch(() => null);
          if (blob) await playKokoro(blob, runId);
          else await playBrowser(part, runId);
        } else await playBrowser(part, runId);
      }
      spokeAtRef.current = Date.now();
      if (runId === runIdRef.current) resume();
    },
    [go, playBrowser, playKokoro, resume, say],
  );

  // Reminders and the morning brief. While this page is listening it speaks
  // them and the background desktop app keeps its mic off (no double answers).
  useEffect(() => {
    const id = setInterval(() => {
      const listening = streamRef.current ? 1 : 0;
      fetch(`/v1/ultron/events?client=hud&listening=${listening}`, { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          for (const ev of d?.events ?? []) {
            if (phaseRef.current === 'idle' || phaseRef.current === 'listening') void announce(ev.text);
            else say({ role: 'system', text: ev.text });
          }
        })
        .catch(() => undefined);
    }, 4000);
    return () => clearInterval(id);
  }, [announce, say]);

  /** Shared by both ears: filter noise, apply the wake word, then answer. */
  const handleHeard = useCallback(
    async (raw: string) => {
      let said = raw.trim();
      console.info('[ultron] heard:', JSON.stringify(said));
      // Always listening: speaking over Ultron interrupts it (echo of its own
      // voice was already filtered out by the recognizer).
      if (phaseRef.current === 'thinking' || phaseRef.current === 'speaking') {
        if (!settingsRef.current.bargeIn) return;
        interrupt();
      }
      // "stop" / "wait" just silences Ultron (already done above); no reply.
      if (STOP_WORDS.test(said)) return resume();
      const ignore = (why: string) => {
        if (said) setLog((l) => [...l, { role: 'system', text: `Ignored “${said}” (${why}).` }]);
        resume();
      };
      // Whisper hallucinates short filler on near-silence; ignore it.
      if (said.length < 2 || /^(thank you\.?|you\.?|bye\.?|\.+)$/i.test(said)) return ignore('sounded like noise');
      if (settingsRef.current.wakeWord) {
        // ponytail: fuzzy list of how speech-to-text tends to mishear "Ultron".
        const WAKE = /\b(ultron|ultrons|ultran|altron|alltron|all tron|ul tron|ultra on)\b/i;
        // Only the first question needs the wake word; follow-ups within
        // FOLLOW_UP_MS of Ultron finishing a reply are heard directly.
        const awake = Date.now() < awakeRef.current;
        if (!awake && !WAKE.test(said)) return ignore('no “Ultron” wake word — turn it off in Settings to talk freely');
        said = said.replace(new RegExp(`^.*?${WAKE.source}[,.!?]?\\s*`, 'i'), '') || 'Yes?';
      }
      await respond(said);
    },
    [interrupt, respond, resume],
  );
  heardRef.current = (said) => void handleHeard(said);
  bargeRef.current = () => {
    interrupt();
    resume();
  };

  const finishUtterance = useCallback(async () => {
    go('thinking');
    const blob = await stopRecorder();
    console.info('[ultron] utterance recorded:', blob?.size ?? 0, 'bytes');
    if (!blob || blob.size < 2000) return resume();
    try {
      const { text } = await transcribeAudio(blob, 'utterance.webm');
      await handleHeard(text || '');
    } catch (e) {
      say({ role: 'system', text: `Didn't catch that: ${(e as Error).message}` });
      resume();
    }
  }, [go, handleHeard, resume, say, stopRecorder]);

  // ---------------------------------------------------------------- session
  const startMic = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const ctx = ctxRef.current ?? new AudioContext();
      ctxRef.current = ctx;
      await ctx.resume().catch(() => undefined); // created suspended in some browsers
      const mic = ctx.createAnalyser();
      mic.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(mic);
      streamRef.current = stream;
      micAnalyserRef.current = mic;
      vadRef.current.floor = 0.01;
      if (phaseRef.current === 'idle') resume();
    } catch (e) {
      say({ role: 'system', text: `Microphone unavailable: ${(e as Error).message}` });
    }
  }, [resume, say]);

  const stopMic = useCallback(() => {
    void stopRecorder();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    micAnalyserRef.current = null;
    if (phaseRef.current === 'listening') go('idle');
  }, [go, stopRecorder]);

  const shutdown = useCallback(() => {
    interrupt();
    stopMic();
    void ctxRef.current?.close();
    ctxRef.current = null;
    outAnalyserRef.current = null;
    go('idle');
  }, [go, interrupt, stopMic]);

  /** Core / Space: start listening, stop listening, or interrupt a reply. */
  const onCore = useCallback(() => {
    const p = phaseRef.current;
    if (p === 'thinking' || p === 'speaking') {
      interrupt();
      resume();
    } else if (streamRef.current) stopMic();
    else void startMic();
  }, [interrupt, resume, startMic, stopMic]);

  const sendTyped = (e: React.FormEvent) => {
    e.preventDefault();
    const t = draft.trim();
    if (!t) return;
    setDraft('');
    interrupt();
    void stopRecorder();
    void respond(t);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement)?.closest('input, textarea, select');
      if (e.code === 'Space' && !typing) {
        e.preventDefault();
        onCore();
      } else if (e.key === 'Escape') {
        if (showSettings) setShowSettings(false);
        else if (showPlugins) setShowPlugins(false);
        else if (actions) setActions(null);
        else {
          shutdown();
          navigate('/');
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [actions, navigate, onCore, showPlugins, showSettings, shutdown]);

  useEffect(() => () => shutdown(), [shutdown]);

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    const loadVoices = () => setVoices(speechSynthesis.getVoices());
    loadVoices();
    speechSynthesis.addEventListener('voiceschanged', loadVoices);
    return () => {
      clearInterval(id);
      speechSynthesis.removeEventListener('voiceschanged', loadVoices);
    };
  }, []);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [log]);

  // ------------------------------------------------------- VAD + spectrum loop
  useEffect(() => {
    const canvas = canvasRef.current;
    const g = canvas ? canvas.getContext('2d') : null;
    const buf = new Float32Array(1024);
    const mesh = makeMesh();
    let lastPhase = '';
    let raf = 0;

    const rms = (a: AnalyserNode | null) => {
      if (!a) return 0;
      a.getFloatTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
      return Math.sqrt(s / buf.length);
    };

    const frame = (t: number) => {
      raf = requestAnimationFrame(frame);
      const p = phaseRef.current;
      const micLevel = rms(micAnalyserRef.current);

      if (p === 'listening' && recorderRef.current) {
        const v = vadRef.current;
        const thr = Math.max(THRESHOLDS[settingsRef.current.sensitivity - 1] ?? 0.018, v.floor * 3);
        if (!v.speech) v.floor = v.floor * 0.98 + Math.min(micLevel, 0.05) * 0.02;
        if (micLevel > thr) {
          v.belowSince = 0;
          if (!v.aboveSince) v.aboveSince = t;
          if (!v.speech && t - v.aboveSince > ONSET_MS) {
            v.speech = true;
            v.speechStart = t;
          }
        } else {
          v.aboveSince = 0;
          if (!v.belowSince) v.belowSince = t;
        }
        if (v.speech && ((v.belowSince && t - v.belowSince > settingsRef.current.pauseMs) || t - v.speechStart > MAX_UTTERANCE_MS)) {
          void finishUtterance();
        } else if (!v.speech && t - v.recStart > IDLE_RECORDER_RESET_MS) {
          void stopRecorder().then(() => phaseRef.current === 'listening' && startRecorder());
        }
      }

      // Browser voices expose no audio stream, so animate a synthetic level.
      const speakingLevel = outAnalyserRef.current && sourceRef.current
        ? rms(outAnalyserRef.current) * 4
        : 0.35 + 0.25 * Math.sin(t / 90) * Math.sin(t / 233);
      const target = p === 'speaking' ? speakingLevel : p === 'listening' ? micLevel * 6 : 0;
      levelRef.current += (Math.min(target, 1) - levelRef.current) * 0.25;
      const lvl = levelRef.current;
      audioSignalRef.current.amplitude = lvl;
      audioSignalRef.current.wordPulse = p === 'speaking' ? Math.max(0, Math.sin(t / 70)) : 0;

      if (canvas && g) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const size = canvas.clientWidth;
        if (canvas.width !== Math.round(size * dpr)) {
          canvas.width = canvas.height = Math.round(size * dpr);
        }
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, size, size);
        const c = size / 2;
        const col = ACCENTS[settingsRef.current.accent].c;

        if (p !== lastPhase) {
          fire(mesh, p === 'thinking' ? 14 : p === 'idle' ? 2 : 8, 6);
          lastPhase = p;
        }
        const rate = p === 'thinking' ? 0.45 : p === 'idle' ? 0.012 : 0.03 + lvl * 0.9;
        if (Math.random() < rate) fire(mesh, 1 + Math.floor(lvl * 3), 4);
        drawSphere(g, mesh, c, size * 0.26, t, lvl, col);
      }
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [finishUtterance, startRecorder, stopRecorder]);

  // ------------------------------------------------------------------- nyxelra v2.0 state
  const [weatherMode, setWeatherMode] = useState<'auto' | WeatherPresetId>('auto');
  const [wind, setWind] = useState(0.6);
  const [quality, setQuality] = useState<QualityTier>('auto');
  const [spinNonce, setSpinNonce] = useState(0);
  const [resetNonce, setResetNonce] = useState(0);
  const [fps, setFps] = useState(60);
  const [brokenThreads, setBrokenThreads] = useState(0);
  const [controlsOpen, setControlsOpen] = useState(true);
  const [drawerTab, setDrawerTab] = useState<'ai' | 'web'>('ai');
  const [showWebHelp, setShowWebHelp] = useState(false);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [chatsOpen, setChatsOpen] = useState(false);
  const [chatSearch, setChatSearch] = useState('');
  const [activeChatId, setActiveChatId] = useState(() => `chat-${Date.now().toString(36)}`);
  const [savedChats, setSavedChats] = useState<SavedChat[]>(() => loadSavedChats());
  const [backendOnline, setBackendOnline] = useState(true);
  const audioSignalRef = useRef({ amplitude: 0, wordPulse: 0 });
  const activeWeather: WeatherPresetId = weatherMode === 'auto' ? getCircadianPreset(now) : weatherMode;

  useEffect(() => {
    const checkHealth = () => {
      fetch('/health')
        .then((r) => setBackendOnline(r.ok))
        .catch(() => setBackendOnline(false));
    };
    checkHealth();
    const id = setInterval(checkHealth, 12000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (log.length > 0) {
      setSavedChats(upsertSavedChat(activeChatId, settings.assistantMode || 'general', log));
    }
  }, [log, activeChatId, settings.assistantMode]);

  const handleQuickModelChange = async (value: string) => {
    if (value === '__hybrid__') {
      update({ model: 'ultron-free' });
      await saveHybridConfig({ mode: 'hybrid' });
    } else if (value === '__cloud__') {
      update({ model: 'ultron-free' });
      await saveHybridConfig({ mode: 'cloud_first' });
    } else {
      update({ model: value });
      await saveHybridConfig({ mode: 'local_only', local_model: value });
    }
  };

  const startNewChat = () => {
    interrupt();
    historyRef.current = [];
    setLog([]);
    setActiveChatId(`chat-${Date.now().toString(36)}`);
  };

  const loadChat = (chat: SavedChat) => {
    interrupt();
    setActiveChatId(chat.id);
    update({ assistantMode: chat.mode });
    historyRef.current = chat.lines
      .filter((l) => l.role !== 'system')
      .map((l) => ({ role: l.role === 'user' ? 'user' : 'assistant', content: l.text }));
    setLog(chat.lines.map((l) => ({ role: l.role === 'user' ? 'user' : l.role === 'system' ? 'system' : 'ultron', text: l.text })));
    setTranscriptOpen(true);
    setChatsOpen(false);
  };

  // ------------------------------------------------------------------- view
  const accent = ACCENTS[settings.accent].c;
  const listening = !!streamRef.current && phase !== 'idle';
  const statusText = {
    idle: 'Standby',
    listening:
      settings.wakeWord && now.getTime() >= awakeUntil
        ? 'Listening for “Ultron”'
        : settings.wakeWord
          ? `Listening · follow-up ${Math.max(0, Math.ceil((awakeUntil - now.getTime()) / 1000))}s`
          : 'Listening',
    thinking: 'Processing',
    speaking: 'Speaking',
  }[phase];

  const brainModeLabel =
    hybridStatus?.mode === 'local_only' || (hybridStatus == null && settings.model !== 'ultron-free')
      ? 'Local Only'
      : hybridStatus?.mode === 'cloud_first'
        ? 'Cloud First'
        : 'Hybrid · Auto';
  const activeProviderCount = hybridStatus ? hybridStatus.providers.filter((p) => p.healthy).length : null;
  const brainSummary = activeProviderCount !== null ? `${brainModeLabel} · ${activeProviderCount} active` : brainModeLabel;
  const answeredBy =
    hybridStatus?.last_served && hybridStatus.last_served.at >= lastDirectServeAtRef.current - 1
      ? `${hybridStatus.last_served.label}${hybridStatus.last_served.latency_ms != null ? ` (${hybridStatus.last_served.latency_ms} ms)` : ''}`
      : stats.served;
  const activePluginsCount = plugins.filter((p) => p.enabled).length;
  const localModelOptions = Array.from(
    new Set([
      ...(hybridStatus?.ollama_models ?? []),
      ...(hybridStatus?.local_model ? [hybridStatus.local_model] : []),
      ...FALLBACK_LOCAL_MODELS,
    ]),
  );
  const providersList = hybridStatus?.providers?.length ? hybridStatus.providers : FALLBACK_PROVIDERS;

  const saveProviderKey = async (providerId: string) => {
    const rawKey = (keyDrafts[providerId] ?? '').trim();
    const isCustom = providerId === 'custom';
    if (!isCustom && !rawKey) return;
    setProviderBusy((b) => ({ ...b, [providerId]: true }));
    setProviderFeedback((f) => {
      const next = { ...f };
      delete next[providerId];
      return next;
    });
    const payload: Record<string, unknown> = {};
    if (rawKey) payload.api_keys = { [providerId]: rawKey };
    if (isCustom) {
      payload.custom_base_url = customBaseUrl.trim();
      payload.custom_model = customModel.trim();
    }
    const res = await saveHybridConfig(payload, isCustom);
    setProviderBusy((b) => ({ ...b, [providerId]: false }));
    if (res) {
      if (rawKey) setKeyDrafts((d) => ({ ...d, [providerId]: '' }));
      setProviderFeedback((f) => ({ ...f, [providerId]: { ok: true, text: 'Saved' } }));
    } else {
      setProviderFeedback((f) => ({ ...f, [providerId]: { ok: false, text: 'Save failed' } }));
    }
  };

  const togglePlugin = async (p: PluginItem) => {
    setPluginError('');
    setPluginBusy((b) => ({ ...b, [p.id]: true }));
    try {
      const r = await fetch('/v1/ultron/plugins', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ ...p, enabled: !p.enabled }),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((d as { detail?: string }).detail || `HTTP ${r.status}`);
      await refreshPlugins();
    } catch (e) {
      setPluginError((e as Error).message);
    } finally {
      setPluginBusy((b) => ({ ...b, [p.id]: false }));
    }
  };

  const testPluginById = async (id: string) => {
    setPluginError('');
    setPluginBusy((b) => ({ ...b, [id]: true }));
    try {
      const r = await fetch(`/v1/ultron/plugins/${encodeURIComponent(id)}/test`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: '{}',
      });
      const d = (await r.json().catch(() => ({}))) as PluginTestResult & { detail?: string };
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      setPluginTests((t) => ({ ...t, [id]: d }));
    } catch (e) {
      setPluginTests((t) => ({ ...t, [id]: { ok: false, latency_ms: 0, detail: (e as Error).message } }));
    } finally {
      setPluginBusy((b) => ({ ...b, [id]: false }));
    }
  };

  const deletePluginById = async (id: string) => {
    setPluginError('');
    setPluginBusy((b) => ({ ...b, [id]: true }));
    try {
      const r = await fetch(`/v1/ultron/plugins/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        headers: authHeaders(),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((d as { detail?: string }).detail || `HTTP ${r.status}`);
      setPluginTests((t) => {
        const next = { ...t };
        delete next[id];
        return next;
      });
      await refreshPlugins();
    } catch (e) {
      setPluginError((e as Error).message);
    } finally {
      setPluginBusy((b) => ({ ...b, [id]: false }));
    }
  };

  const addTemplatePlugin = async (tpl: PluginItem) => {
    setPluginError('');
    setPluginBusy((b) => ({ ...b, [tpl.id]: true }));
    try {
      const payload = { ...tpl, enabled: true };
      delete payload.builtin_template;
      const r = await fetch('/v1/ultron/plugins', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((d as { detail?: string }).detail || `HTTP ${r.status}`);
      await refreshPlugins();
    } catch (e) {
      setPluginError((e as Error).message);
    } finally {
      setPluginBusy((b) => ({ ...b, [tpl.id]: false }));
    }
  };

  const submitNewPlugin = async (e: React.FormEvent) => {
    e.preventDefault();
    setPluginError('');
    const slug = newPlugin.id.trim().toLowerCase();
    if (!slug) {
      setPluginError('Plugin ID / slug is required (e.g. my-coder).');
      return;
    }
    const payload: Record<string, unknown> = {
      id: slug,
      name: newPlugin.name.trim() || slug,
      kind: newPlugin.kind,
      description: newPlugin.description.trim(),
      enabled: true,
    };
    if (newPlugin.kind === 'openai_bot') {
      payload.base_url = newPlugin.base_url.trim();
      payload.model = newPlugin.model.trim();
      if (newPlugin.system_prompt.trim()) payload.system_prompt = newPlugin.system_prompt.trim();
      if (newPlugin.secret.trim()) payload.api_key = newPlugin.secret.trim();
    } else if (newPlugin.kind === 'a2a_bot' || newPlugin.kind === 'webhook_bot') {
      payload.url = newPlugin.url.trim();
      if (newPlugin.secret.trim()) payload.token = newPlugin.secret.trim();
    } else if (newPlugin.kind === 'mcp_server') {
      if (newPlugin.url.trim()) payload.url = newPlugin.url.trim();
      else {
        payload.command = newPlugin.command.trim();
        payload.args = newPlugin.argsText
          .split(/\s+/)
          .map((x) => x.trim())
          .filter(Boolean);
      }
      if (newPlugin.secret.trim()) payload.token = newPlugin.secret.trim();
    } else if (newPlugin.kind === 'builtin_agent') {
      payload.agent = newPlugin.agent;
      if (newPlugin.model.trim()) payload.model = newPlugin.model.trim();
      if (newPlugin.system_prompt.trim()) payload.system_prompt = newPlugin.system_prompt.trim();
    }

    setPluginBusy((b) => ({ ...b, __new__: true }));
    try {
      const r = await fetch('/v1/ultron/plugins', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((d as { detail?: string }).detail || `HTTP ${r.status}`);
      setNewPlugin({
        id: '',
        name: '',
        kind: newPlugin.kind,
        description: '',
        base_url: '',
        model: '',
        url: '',
        command: '',
        argsText: '',
        agent: 'deep_research',
        system_prompt: '',
        secret: '',
      });
      await refreshPlugins();
    } catch (err) {
      setPluginError((err as Error).message);
    } finally {
      setPluginBusy((b) => ({ ...b, __new__: false }));
    }
  };

  const currentModelSelect =
    hybridStatus?.mode === 'local_only' || settings.model !== 'ultron-free'
      ? hybridStatus?.local_model || settings.model
      : hybridStatus?.mode === 'cloud_first'
        ? '__cloud__'
        : '__hybrid__';

  const liveConnectionText =
    phase !== 'idle'
      ? statusText
      : !backendOnline
        ? 'Offline'
        : hybridStatus?.mode === 'local_only'
          ? `Local AI · ${hybridStatus.local_model || settings.model}`
          : hybridStatus
            ? `Ready · ${hybridStatus.local_model || 'Hybrid'}`
            : 'Local AI Ready';

  return (
    <div className={`jv jv-${phase}`} style={{ '--acc': accent } as React.CSSProperties}>
      <style>{CSS}</style>
      <TensionCanvas
        weatherPreset={activeWeather}
        wind={wind}
        quality={quality}
        spinNonce={spinNonce}
        resetNonce={resetNonce}
        aiPhase={phase}
        audioSignalRef={audioSignalRef}
        onFps={setFps}
        onWebStats={setBrokenThreads}
      />

      <header className="jv-top">
        <div className="cv-top-left">
          <div className="cv-pill cv-brand-pill">
            <span className={`jv-dot ${backendOnline ? '' : 'off'}`} />
            <span>Nyxelra v2.0</span>
            <span className="cv-dim">{liveConnectionText}</span>
          </div>

          <select
            className="cv-pill cv-model-select"
            aria-label="Model and Provider Switcher"
            value={currentModelSelect}
            onChange={(e) => void handleQuickModelChange(e.target.value)}
          >
            <option value="__hybrid__">Hybrid · Auto</option>
            <option value="__cloud__">Cloud First</option>
            {localModelOptions.map((m) => (
              <option key={m} value={m}>Local · {m}</option>
            ))}
          </select>

          <button
            type="button"
            className={`cv-pill ${transcriptOpen || log.length > 0 ? 'active' : ''}`}
            onClick={() => setTranscriptOpen((v) => !v)}
          >
            <MessageSquare size={13} />
            <span>Transcript ({log.length})</span>
          </button>
          <button
            type="button"
            className={`cv-pill ${chatsOpen ? 'active' : ''}`}
            onClick={() => setChatsOpen((v) => !v)}
            title="Saved Chats & Export"
          >
            <History size={13} />
            <span>Chats ({savedChats.length})</span>
          </button>
          <button type="button" className="cv-pill" onClick={() => navigate('/chat')} title="Full Chat Workspace">
            <MessageSquare size={13} />
            <span>Workspace</span>
          </button>
          <button type="button" className="cv-pill" onClick={() => navigate('/dashboard')} title="Telemetry Dashboard">
            <LayoutDashboard size={13} />
            <span>Dashboard</span>
          </button>
        </div>

        <div className="jv-top-right">
          <div className="jv-clock" aria-label="Current time">
            <span>{now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
            <small>{WEATHER_PRESETS[activeWeather].label} · {weatherMode === 'auto' ? 'Auto' : 'Manual'}</small>
          </div>
          <button
            type="button"
            className="jv-icon"
            onClick={() => update({ soundEnabled: !settings.soundEnabled })}
            aria-label={settings.soundEnabled ? 'Mute voice output' : 'Enable voice output'}
            title={settings.soundEnabled ? 'Voice output on' : 'Voice output muted'}
          >
            {settings.soundEnabled ? <Volume2 size={17} /> : <VolumeX size={17} />}
          </button>
          <button className="jv-icon" onClick={openPlugins} aria-label="Connected Tools & Plugins" title="Connected Tools & Plugins">
            <Plug size={17} />
          </button>
          <button className="jv-icon" onClick={openActions} aria-label="Activity log" title="Activity log">
            <History size={17} />
          </button>
          <button className="jv-icon" onClick={openSettings} aria-label="Advanced Settings" title="Advanced Settings">
            <Settings2 size={17} />
          </button>
          <button
            type="button"
            className="cv-pill"
            onClick={() => setControlsOpen((v) => !v)}
            aria-expanded={controlsOpen}
          >
            <span>Controls</span>
            <ChevronDown size={13} style={{ transform: controlsOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.2s' }} />
          </button>
        </div>
      </header>

      <main className="cv-hud-layer">
        {(transcriptOpen || log.length > 0 || heardLive) && (
          <aside className="cv-transcript-card" aria-label="Transcript">
            <div className="cv-card-head">
              <span>{brainSummary} · {answeredBy}</span>
              <div className="cv-card-head-actions">
                <button
                  type="button"
                  className="cv-close-mini"
                  onClick={() =>
                    exportChatMarkdown({
                      id: activeChatId,
                      title: 'Nyxelra Conversation',
                      mode: settings.assistantMode || 'general',
                      updatedAt: new Date().toISOString(),
                      lines: log.map((l) => ({ role: l.role === 'user' ? 'user' : l.role === 'system' ? 'system' : 'nyxelra', text: l.text })),
                    })
                  }
                  title="Export Markdown"
                >
                  <Download size={12} />
                </button>
                <button type="button" className="cv-close-mini" onClick={() => setTranscriptOpen(false)} aria-label="Hide transcript">
                  <X size={13} />
                </button>
              </div>
            </div>
            <div ref={logRef} className="jv-log-body" aria-live="polite">
              {log.length === 0 && <p className="jv-hint">Ask or command Nyxelra below, or tap the mic.</p>}
              {log.map((l, i) => (
                <p key={i} className={`jv-line jv-${l.role}`}>
                  <b>{l.role === 'user' ? 'You' : l.role === 'ultron' ? 'Nyxelra' : 'System'}</b>
                  {l.text || <span className="jv-dots" aria-label="thinking">···</span>}
                </p>
              ))}
            </div>
            {heardLive && <p className="jv-live" aria-live="polite">“{heardLive}”</p>}
          </aside>
        )}

        {chatsOpen && (
          <aside className="cv-transcript-card cv-chats-drawer" aria-label="Saved Chats">
            <div className="cv-card-head">
              <span>Saved Conversations</span>
              <div className="cv-card-head-actions">
                <button type="button" className="cv-auto-chip on" onClick={startNewChat}>
                  <Plus size={11} /> New
                </button>
                <button type="button" className="cv-close-mini" onClick={() => setChatsOpen(false)} aria-label="Close saved chats">
                  <X size={13} />
                </button>
              </div>
            </div>
            <div className="cv-search-wrap">
              <Search size={12} />
              <input
                value={chatSearch}
                onChange={(e) => setChatSearch(e.target.value)}
                placeholder="Search saved chats…"
              />
            </div>
            <div className="cv-saved-list">
              {savedChats
                .filter((c) => c.title.toLowerCase().includes(chatSearch.trim().toLowerCase()))
                .map((c) => (
                  <div key={c.id} className={`cv-saved-item ${c.id === activeChatId ? 'active' : ''}`}>
                    <button type="button" className="cv-saved-load" onClick={() => loadChat(c)}>
                      <span>{c.title}</span>
                      <small>{c.mode} · {c.lines.length} msgs</small>
                    </button>
                    <button type="button" className="cv-close-mini" onClick={() => exportChatMarkdown(c)} title="Export Markdown">
                      MD
                    </button>
                    <button type="button" className="cv-close-mini" onClick={() => exportChatJson(c)} title="Export JSON">
                      JSON
                    </button>
                    <button
                      type="button"
                      className="cv-close-mini"
                      onClick={() => setSavedChats(deleteSavedChat(c.id))}
                      title="Delete chat"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
              {savedChats.length === 0 && <p className="jv-hint">No saved conversations yet.</p>}
            </div>
          </aside>
        )}

        {controlsOpen && (
          <aside className="cv-panel" aria-label="Nyxelra Controls">
            <div className="cv-drawer-tabs">
              <button
                type="button"
                className={`cv-tab-btn ${drawerTab === 'ai' ? 'selected' : ''}`}
                onClick={() => setDrawerTab('ai')}
              >
                AI Settings
              </button>
              <button
                type="button"
                className={`cv-tab-btn ${drawerTab === 'web' ? 'selected' : ''}`}
                onClick={() => setDrawerTab('web')}
              >
                Atmosphere &amp; Web
              </button>
            </div>

            {drawerTab === 'ai' ? (
              <div className="cv-ai-settings">
                <label className="cv-field-col">
                  <span className="cv-eyebrow">Model / Provider</span>
                  <select value={currentModelSelect} onChange={(e) => void handleQuickModelChange(e.target.value)}>
                    <option value="__hybrid__">Hybrid · Auto</option>
                    <option value="__cloud__">Cloud First</option>
                    {localModelOptions.map((m) => (
                      <option key={m} value={m}>Local · {m}</option>
                    ))}
                  </select>
                </label>

                <label className="cv-field-col">
                  <span className="cv-eyebrow">Assistant Mode</span>
                  <select
                    value={settings.assistantMode || 'general'}
                    onChange={(e) => update({ assistantMode: e.target.value as AssistantModeId })}
                  >
                    {ASSISTANT_MODES.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </label>

                <div className="cv-slider-row">
                  <div className="cv-slider-meta">
                    <span>Temperature</span>
                    <span className="cv-tnum">{(settings.temperature ?? 0.6).toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.2}
                    step={0.05}
                    value={settings.temperature ?? 0.6}
                    onChange={(e) => update({ temperature: Number(e.target.value) })}
                    className="cv-range"
                  />
                </div>

                <label className="cv-field-col">
                  <span className="cv-eyebrow">System Prompt Override</span>
                  <textarea
                    rows={2}
                    value={settings.customSystemPrompt ?? ''}
                    onChange={(e) => update({ customSystemPrompt: e.target.value })}
                    placeholder="Optional custom persona or rules…"
                  />
                </label>

                <div className="cv-ai-toggles">
                  <button
                    type="button"
                    className={`cv-auto-chip ${settings.soundEnabled ? 'on' : ''}`}
                    onClick={() => update({ soundEnabled: !settings.soundEnabled })}
                  >
                    {settings.soundEnabled ? 'Voice TTS: On' : 'Voice TTS: Off'}
                  </button>
                  <button type="button" className="cv-auto-chip" onClick={openPlugins}>
                    Tools ({activePluginsCount})
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div className="cv-panel-head">
                  <span className="cv-eyebrow">Atmosphere</span>
                  <div className="cv-card-head-actions">
                    <button
                      type="button"
                      className={`cv-auto-chip ${weatherMode === 'auto' ? 'on' : ''}`}
                      onClick={() => setWeatherMode('auto')}
                      title="Sync lighting with local system time"
                    >
                      Auto
                    </button>
                    <button
                      type="button"
                      className="cv-close-mini"
                      onClick={() => setShowWebHelp((v) => !v)}
                      title="Web & camera interaction help"
                      aria-label="Web interaction help"
                    >
                      <HelpCircle size={14} />
                    </button>
                  </div>
                </div>

                {showWebHelp && (
                  <p className="cv-help-note">
                    Drag web threads to pluck them (pull past limit to snap). Drag empty space to orbit, scroll to zoom, WASD to fly.
                  </p>
                )}

                <div className="cv-weather-grid" role="radiogroup" aria-label="Weather preset">
                  {(['dawn', 'golden', 'moonlit', 'storm'] as WeatherPresetId[]).map((id) => {
                    const p = WEATHER_PRESETS[id];
                    const selected = activeWeather === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        className={`cv-weather-btn ${selected ? 'selected' : ''}`}
                        onClick={() => setWeatherMode(id)}
                      >
                        <span className="cv-swatches">
                          <i style={{ background: p.swatchA }} />
                          <i style={{ background: p.swatchB }} />
                        </span>
                        <span>{p.label}</span>
                      </button>
                    );
                  })}
                </div>

                <div className="cv-slider-row">
                  <div className="cv-slider-meta">
                    <span>Wind</span>
                    <span className="cv-tnum">{wind.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.01}
                    value={wind}
                    onChange={(e) => setWind(Number(e.target.value))}
                    className="cv-range"
                  />
                </div>

                <div className="cv-panel-actions">
                  <button type="button" className="cv-primary-btn" onClick={() => setSpinNonce((n) => n + 1)}>
                    <Sparkles size={14} /> Spin a new web
                  </button>
                  <button type="button" className="cv-reset-btn" onClick={() => setResetNonce((n) => n + 1)}>
                    <RotateCcw size={12} /> Reset
                  </button>
                </div>

                <div className="cv-quality-wrap">
                  <span className="cv-eyebrow">Quality</span>
                  <div className="cv-quality-grid" role="radiogroup" aria-label="Render quality">
                    {(['auto', 'high', 'med', 'low'] as QualityTier[]).map((q) => (
                      <button
                        key={q}
                        type="button"
                        role="radio"
                        aria-checked={quality === q}
                        className={`cv-q-btn ${quality === q ? 'selected' : ''}`}
                        onClick={() => setQuality(q)}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                  <div className="cv-fps-line">
                    WebGL · {quality} · ~{fps} fps{brokenThreads > 0 ? ` · ${brokenThreads} snapped` : ''}
                  </div>
                </div>
              </>
            )}
          </aside>
        )}
      </main>

      <div className="cv-bottom-dock cv-bottom-clean">
        <div className="cv-modes-bar" role="radiogroup" aria-label="Assistant modes">
          {ASSISTANT_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="radio"
              aria-checked={(settings.assistantMode || 'general') === m.id}
              className={`cv-mode-pill ${(settings.assistantMode || 'general') === m.id ? 'selected' : ''}`}
              onClick={() => update({ assistantMode: m.id })}
            >
              {m.label}
            </button>
          ))}
        </div>

        <form className="jv-bar" onSubmit={sendTyped}>
          <button type="button" className={`jv-mic ${listening ? 'on' : ''}`} onClick={onCore} aria-label={listening ? 'Stop listening' : 'Start listening'}>
            {phase === 'speaking' || phase === 'thinking' ? <Square size={16} /> : listening ? <Mic size={17} /> : <MicOff size={17} />}
          </button>
          <label className="sr-only" htmlFor="jv-input">Ask or command Nyxelra</label>
          <input id="jv-input" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Ask or command Nyxelra…" autoComplete="off" />
          <button type="submit" className="cv-send-btn" aria-label="Send" disabled={!draft.trim()}>
            <Send size={15} />
          </button>
        </form>
      </div>

      {actions && (
        <div className="jv-scrim" onClick={() => setActions(null)}>
          <aside className="jv-drawer jv-actions" role="dialog" aria-label="Activity log" onClick={(e) => e.stopPropagation()}>
            <div className="jv-drawer-head">
              <h2>Activity</h2>
              <button className="jv-icon" onClick={() => setActions(null)} aria-label="Close activity log">
                <X size={18} />
              </button>
            </div>
            <p className="jv-hint">Every tool Nyxelra used, newest first. Secrets and codes are hidden.</p>
            {actions.length === 0 && <p className="jv-hint">Nothing yet.</p>}
            <ol>
              {actions.map((a, i) => (
                <li key={i}>
                  <div>
                    <b>{a.tool}</b>
                    <time>
                      {new Date(a.ts * 1000).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })} · {a.channel}
                    </time>
                  </div>
                  {a.args !== '{}' && <code>{a.args}</code>}
                  <span>{a.result}</span>
                </li>
              ))}
            </ol>
          </aside>
        </div>
      )}

      {showSettings && (
        <div className="jv-scrim" onClick={() => setShowSettings(false)}>
          <aside className="jv-drawer jv-drawer-wide" role="dialog" aria-label="Nyxelra settings" onClick={(e) => e.stopPropagation()}>
            <div className="jv-drawer-head">
              <h2>Settings</h2>
              <button className="jv-icon" onClick={() => setShowSettings(false)} aria-label="Close settings">
                <X size={18} />
              </button>
            </div>

            <fieldset>
              <legend>Theme</legend>
              <div className="jv-swatches">
                {(Object.keys(ACCENTS) as Accent[]).map((k) => (
                  <button
                    key={k}
                    className={settings.accent === k ? 'on' : ''}
                    style={{ '--sw': ACCENTS[k].c } as React.CSSProperties}
                    onClick={() => update({ accent: k })}
                    aria-label={ACCENTS[k].label}
                    aria-pressed={settings.accent === k}
                  />
                ))}
              </div>
            </fieldset>

            <section className="jv-section" aria-label="Hybrid Brain & Free Cloud APIs">
              <div className="jv-section-head">
                <h3>Hybrid Brain &amp; Free Cloud APIs</h3>
                <button
                  type="button"
                  className="jv-mini-btn"
                  onClick={() => {
                    setShowSettings(false);
                    openPlugins();
                  }}
                >
                  <Plug size={14} /> Bots &amp; Plugins ({activePluginsCount})
                </button>
              </div>
              {hybridError && <p className="jv-err">{hybridError}</p>}

              <label>
                Brain Mode
                <select
                  value={hybridStatus?.mode ?? (settings.model === 'ultron-free' ? 'hybrid' : 'local_only')}
                  onChange={(e) => void saveHybridConfig({ mode: e.target.value as HybridMode })}
                >
                  <option value="hybrid">Hybrid Auto (Free Cloud + Local)</option>
                  <option value="cloud_first">Cloud First (Fastest Free APIs)</option>
                  <option value="local_only">Local Only (100% Offline)</option>
                </select>
              </label>

              <label>
                Local Model
                <select
                  value={hybridStatus?.local_model ?? (settings.model !== 'ultron-free' ? settings.model : LOCAL_MODEL)}
                  onChange={(e) => void saveHybridConfig({ local_model: e.target.value })}
                >
                  {localModelOptions.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label className="jv-check">
                <input
                  type="checkbox"
                  checked={hybridStatus?.privacy_local ?? true}
                  onChange={(e) => void saveHybridConfig({ privacy_local: e.target.checked })}
                />
                Keep private PC queries off zero-key public cloud
              </label>

              <label className="jv-check">
                <input
                  type="checkbox"
                  checked={hybridStatus?.zero_key_cloud ?? true}
                  onChange={(e) => void saveHybridConfig({ zero_key_cloud: e.target.checked })}
                />
                Enable zero-key free cloud fallback (Pollinations)
              </label>

              <div className="jv-subhead">Free Cloud APIs (Plug &amp; Play)</div>
              <div className="jv-providers">
                {providersList.map((p) => {
                  const busy = Boolean(providerBusy[p.id]);
                  const fb = providerFeedback[p.id];
                  const isCustom = p.id === 'custom';
                  const needsKey = !NO_KEY_PROVIDERS.has(p.id);
                  const badgeClass = p.cooldown_s > 0 ? 'warn' : p.configured ? 'ok' : 'off';
                  const badgeLabel = p.cooldown_s > 0 ? `Cooldown ${Math.ceil(p.cooldown_s)}s` : p.configured ? 'Ready' : 'Not set';
                  const keyVal = keyDrafts[p.id] ?? '';
                  return (
                    <div key={p.id} className="jv-card">
                      <div className="jv-card-top">
                        <div>
                          <strong>{p.name}</strong>
                          <span className="jv-card-meta">
                            {p.model || (isCustom ? customModel || 'custom model' : 'auto')}
                            {p.last_latency_ms != null ? ` · ${p.last_latency_ms} ms` : ''}
                          </span>
                        </div>
                        <div className="jv-card-actions">
                          <span className={`jv-badge jv-badge-${badgeClass}`}>{badgeLabel}</span>
                          {/^https?:\/\//i.test(p.free_signup_url) && (
                            <a className="jv-link" href={p.free_signup_url} target="_blank" rel="noreferrer">
                              Get key
                            </a>
                          )}
                        </div>
                      </div>

                      {isCustom && (
                        <div className="jv-row-2">
                          <input
                            className="jv-field"
                            value={customBaseUrl}
                            onChange={(e) => setCustomBaseUrl(e.target.value)}
                            placeholder="Base URL (https://.../v1/chat/completions)"
                            aria-label="Custom API Base URL"
                          />
                          <input
                            className="jv-field"
                            value={customModel}
                            onChange={(e) => setCustomModel(e.target.value)}
                            placeholder="Model ID"
                            aria-label="Custom API Model"
                          />
                        </div>
                      )}

                      <div className="jv-card-controls">
                        {needsKey && (
                          <input
                            type="password"
                            className="jv-field"
                            value={keyVal}
                            onChange={(e) => setKeyDrafts((d) => ({ ...d, [p.id]: e.target.value }))}
                            placeholder={p.configured ? '•••••••• (saved — enter new to replace)' : 'Paste API key…'}
                            aria-label={`${p.name} API key`}
                            autoComplete="off"
                          />
                        )}
                        {needsKey && (
                          <button
                            type="button"
                            className="jv-mini-btn"
                            disabled={busy || (!keyVal.trim() && !isCustom)}
                            onClick={() => void saveProviderKey(p.id)}
                          >
                            {busy ? '…' : 'Save'}
                          </button>
                        )}
                        <button
                          type="button"
                          className="jv-mini-btn"
                          disabled={busy}
                          onClick={() => void testHybridProvider(p.id)}
                        >
                          {busy ? '…' : 'Test'}
                        </button>
                      </div>

                      {fb && <p className={`jv-fb ${fb.ok ? 'ok' : 'err'}`}>{fb.text}</p>}
                    </div>
                  );
                })}
              </div>
            </section>

            <label>
              Speech recognition
              <select value={settings.ears} onChange={(e) => update({ ears: e.target.value as Settings['ears'] })}>
                <option value="browser">Instant (browser, live captions; audio goes to Microsoft/Google)</option>
                <option value="whisper">Private (local Whisper, ~2–4 s slower)</option>
              </select>
            </label>

            <label>
              Language you speak
              <select value={settings.lang} onChange={(e) => update({ lang: e.target.value as Settings['lang'] })}>
                <option value="en-IN">English (India)</option>
                <option value="en-GB">English (UK)</option>
                <option value="en-US">English (US)</option>
                <option value="hi-IN">Hindi (Nyxelra replies in Hinglish)</option>
              </select>
            </label>

            <label>
              Voice engine
              <select value={settings.engine} onChange={(e) => update({ engine: e.target.value as Settings['engine'] })}>
                <option value="ultron">Nyxelra (deep, metallic)</option>
                <option value="browser">Instant (browser neural voices)</option>
                <option value="kokoro">Kokoro (local, ~3 s per sentence)</option>
              </select>
            </label>

            {settings.engine === 'browser' ? (
              <label>
                Voice
                <select value={settings.browserVoice} onChange={(e) => update({ browserVoice: e.target.value })}>
                  <option value="">Auto (best British voice)</option>
                  {voices
                    .filter((v) => /^en/i.test(v.lang))
                    .map((v) => (
                      <option key={v.name} value={v.name}>
                        {v.name.replace(/^Microsoft /, '')} · {v.lang}
                      </option>
                    ))}
                </select>
              </label>
            ) : (
              <label>
                Voice
                <select value={settings.kokoroVoice} onChange={(e) => update({ kokoroVoice: e.target.value })}>
                  {KOKORO_VOICES.map(([id, name]) => (
                    <option key={id} value={id}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
            )}

            <label>
              Speaking speed <output>{settings.rate.toFixed(2)}×</output>
              <input type="range" min="0.7" max="1.5" step="0.05" value={settings.rate} onChange={(e) => update({ rate: Number(e.target.value) })} />
            </label>

            <label>
              Replies
              <select value={settings.replyStyle} onChange={(e) => update({ replyStyle: e.target.value as Settings['replyStyle'] })}>
                <option value="short">Short and snappy</option>
                <option value="detailed">Detailed</option>
              </select>
            </label>

            <label>
              Nyxelra calls you
              <input value={settings.callMe} onChange={(e) => update({ callMe: e.target.value })} placeholder="sir" />
            </label>

            <label>
              Created by (stays on this PC)
              <input value={settings.creator} onChange={(e) => update({ creator: e.target.value })} placeholder="Your name" />
            </label>

            <label>
              Pause before Nyxelra answers <output>{(settings.pauseMs / 1000).toFixed(1)} s</output>
              <input type="range" min="800" max="3000" step="100" value={settings.pauseMs} onChange={(e) => update({ pauseMs: Number(e.target.value) })} />
            </label>

            <label className="jv-check">
              <input type="checkbox" checked={settings.bargeIn} onChange={(e) => update({ bargeIn: e.target.checked })} />
              Interrupt Nyxelra by talking over it (best with headphones)
            </label>

            <label>
              Mic sensitivity <output>{['Noisy room', 'Low', 'Normal', 'High', 'Quiet room'][settings.sensitivity - 1]}</output>
              <input type="range" min="1" max="5" step="1" value={settings.sensitivity} onChange={(e) => update({ sensitivity: Number(e.target.value) })} />
            </label>

            <label className="jv-check">
              <input type="checkbox" checked={settings.wakeWord} onChange={(e) => update({ wakeWord: e.target.checked })} />
              Say “Nyxelra” to start (follow-ups within 30 s don’t need it)
            </label>

            <button className="jv-reset" onClick={() => update(DEFAULTS)}>
              Reset to defaults
            </button>
          </aside>
        </div>
      )}

      {showPlugins && (
        <div className="jv-scrim" onClick={() => setShowPlugins(false)}>
          <aside className="jv-drawer jv-drawer-wide" role="dialog" aria-label="AI Bots & Plugins" onClick={(e) => e.stopPropagation()}>
            <div className="jv-drawer-head">
              <h2>AI Bots &amp; Plugins</h2>
              <button className="jv-icon" onClick={() => setShowPlugins(false)} aria-label="Close AI Bots and Plugins">
                <X size={18} />
              </button>
            </div>

            <p className="jv-hint">Say or type @&lt;id&gt; &lt;question&gt;, or just ask Nyxelra normally — it delegates automatically.</p>
            {pluginError && <p className="jv-err">{pluginError}</p>}

            <section className="jv-section" aria-label="Connected AI Bots and MCP Plugins">
              <div className="jv-subhead">Connected AI Bots &amp; MCP Plugins ({plugins.length})</div>
              {plugins.length === 0 && <p className="jv-hint">No plugins connected yet. Add a template below or plug in your own.</p>}
              <div className="jv-providers">
                {plugins.map((p) => {
                  const busy = Boolean(pluginBusy[p.id]);
                  const testRes = pluginTests[p.id];
                  const endpointInfo = p.base_url || p.url || (p.command ? `${p.command} ${(p.args ?? []).join(' ')}`.trim() : p.agent || '');
                  return (
                    <div key={p.id} className="jv-card">
                      <div className="jv-card-top">
                        <div>
                          <strong>
                            {p.name} <span className="jv-slug">@{p.id}</span>
                          </strong>
                          <span className="jv-card-meta">
                            {PLUGIN_KIND_LABELS[p.kind] || p.kind}
                            {p.model ? ` · ${p.model}` : ''}
                            {p.has_secret ? ' · key saved' : ''}
                          </span>
                        </div>
                        <span className={`jv-badge ${p.enabled ? 'jv-badge-ok' : 'jv-badge-off'}`}>
                          {p.enabled ? 'Active' : 'Disabled'}
                        </span>
                      </div>
                      {p.description && <p className="jv-card-desc">{p.description}</p>}
                      {endpointInfo && <code className="jv-card-code">{endpointInfo}</code>}

                      <div className="jv-card-controls">
                        <label className="jv-toggle">
                          <input
                            type="checkbox"
                            checked={p.enabled}
                            disabled={busy}
                            onChange={() => void togglePlugin(p)}
                          />
                          <span>{p.enabled ? 'Enabled' : 'Disabled'}</span>
                        </label>
                        <button type="button" className="jv-mini-btn" disabled={busy} onClick={() => void testPluginById(p.id)}>
                          {busy ? '…' : 'Test'}
                        </button>
                        <button
                          type="button"
                          className="jv-mini-btn jv-danger-btn"
                          disabled={busy}
                          onClick={() => void deletePluginById(p.id)}
                          aria-label={`Delete ${p.name}`}
                          title={`Delete ${p.name}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>

                      {testRes && (
                        <div className={`jv-fb ${testRes.ok ? 'ok' : 'err'}`}>
                          <div>
                            {testRes.ok ? 'OK' : 'Failed'} · {testRes.latency_ms} ms — {testRes.detail}
                          </div>
                          {testRes.discovered_tools && testRes.discovered_tools.length > 0 && (
                            <div className="jv-tools-list">
                              Tools ({testRes.discovered_tools.length}): {testRes.discovered_tools.join(', ')}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            {templates.length > 0 && (
              <section className="jv-section" aria-label="Quick-Add Templates">
                <div className="jv-subhead">Quick-Add Templates</div>
                <div className="jv-providers">
                  {templates.map((tpl) => {
                    const existing = plugins.find((p) => p.id === tpl.id);
                    const busy = Boolean(pluginBusy[tpl.id]);
                    return (
                      <div key={tpl.id} className="jv-card">
                        <div className="jv-card-top">
                          <div>
                            <strong>{tpl.name}</strong>
                            <span className="jv-card-meta">
                              @{tpl.id} · {PLUGIN_KIND_LABELS[tpl.kind] || tpl.kind}
                            </span>
                          </div>
                          <button
                            type="button"
                            className="jv-mini-btn"
                            disabled={busy || Boolean(existing?.enabled)}
                            onClick={() => void addTemplatePlugin(tpl)}
                          >
                            {busy ? '…' : existing?.enabled ? 'Added' : '+ Add & Enable'}
                          </button>
                        </div>
                        {tpl.description && <p className="jv-card-desc">{tpl.description}</p>}
                      </div>
                    );
                  })}
                </div>
              </section>
            )}

            <form className="jv-section jv-plugin-form" onSubmit={submitNewPlugin}>
              <div className="jv-subhead">Plug In New AI Bot / MCP Server</div>

              <div className="jv-row-2">
                <label>
                  ID / slug
                  <input
                    className="jv-field"
                    value={newPlugin.id}
                    onChange={(e) => setNewPlugin((n) => ({ ...n, id: e.target.value }))}
                    placeholder="my-coder"
                    pattern="[a-z0-9][a-z0-9_-]{1,31}"
                    title="Lowercase letters, numbers, hyphens or underscores (2-32 chars)"
                    required
                  />
                </label>
                <label>
                  Name
                  <input
                    className="jv-field"
                    value={newPlugin.name}
                    onChange={(e) => setNewPlugin((n) => ({ ...n, name: e.target.value }))}
                    placeholder="My Coder Bot"
                  />
                </label>
              </div>

              <label>
                Kind
                <select
                  value={newPlugin.kind}
                  onChange={(e) => setNewPlugin((n) => ({ ...n, kind: e.target.value as PluginKind }))}
                >
                  <option value="openai_bot">OpenAI-Compatible Bot (openai_bot)</option>
                  <option value="a2a_bot">A2A Agent (a2a_bot)</option>
                  <option value="webhook_bot">Webhook Bot (webhook_bot)</option>
                  <option value="mcp_server">MCP Server (mcp_server)</option>
                  <option value="builtin_agent">Built-in Agent (builtin_agent)</option>
                </select>
              </label>

              <label>
                Description
                <input
                  className="jv-field"
                  value={newPlugin.description}
                  onChange={(e) => setNewPlugin((n) => ({ ...n, description: e.target.value }))}
                  placeholder="What this bot or MCP server helps Nyxelra with"
                />
              </label>

              {newPlugin.kind === 'openai_bot' && (
                <>
                  <label>
                    Base URL
                    <input
                      className="jv-field"
                      value={newPlugin.base_url}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, base_url: e.target.value }))}
                      placeholder="http://127.0.0.1:11434/v1"
                      required
                    />
                  </label>
                  <label>
                    Model
                    <input
                      className="jv-field"
                      value={newPlugin.model}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, model: e.target.value }))}
                      placeholder="qwen2.5-coder:3b"
                      required
                    />
                  </label>
                  <label>
                    System Prompt (optional)
                    <textarea
                      className="jv-field jv-textarea"
                      rows={2}
                      value={newPlugin.system_prompt}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, system_prompt: e.target.value }))}
                      placeholder="Role instructions for this bot…"
                    />
                  </label>
                </>
              )}

              {(newPlugin.kind === 'a2a_bot' || newPlugin.kind === 'webhook_bot') && (
                <label>
                  Endpoint URL
                  <input
                    className="jv-field"
                    value={newPlugin.url}
                    onChange={(e) => setNewPlugin((n) => ({ ...n, url: e.target.value }))}
                    placeholder="https://example.com/agent"
                    required
                  />
                </label>
              )}

              {newPlugin.kind === 'mcp_server' && (
                <>
                  <label>
                    HTTP MCP URL (leave blank for stdio command)
                    <input
                      className="jv-field"
                      value={newPlugin.url}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, url: e.target.value }))}
                      placeholder="http://127.0.0.1:3001/mcp"
                    />
                  </label>
                  <div className="jv-row-2">
                    <label>
                      Stdio Command
                      <input
                        className="jv-field"
                        value={newPlugin.command}
                        onChange={(e) => setNewPlugin((n) => ({ ...n, command: e.target.value }))}
                        placeholder="npx"
                      />
                    </label>
                    <label>
                      Args (space-separated)
                      <input
                        className="jv-field"
                        value={newPlugin.argsText}
                        onChange={(e) => setNewPlugin((n) => ({ ...n, argsText: e.target.value }))}
                        placeholder="-y @modelcontextprotocol/server-github"
                      />
                    </label>
                  </div>
                </>
              )}

              {newPlugin.kind === 'builtin_agent' && (
                <>
                  <label>
                    Built-in Agent
                    <select
                      value={newPlugin.agent}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, agent: e.target.value }))}
                    >
                      <option value="deep_research">deep_research (Personal Knowledge Base)</option>
                      <option value="orchestrator">orchestrator (Multi-step Reasoning)</option>
                    </select>
                  </label>
                  <label>
                    Model Override (optional)
                    <input
                      className="jv-field"
                      value={newPlugin.model}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, model: e.target.value }))}
                      placeholder="ultron-free"
                    />
                  </label>
                  <label>
                    System Prompt (optional)
                    <textarea
                      className="jv-field jv-textarea"
                      rows={2}
                      value={newPlugin.system_prompt}
                      onChange={(e) => setNewPlugin((n) => ({ ...n, system_prompt: e.target.value }))}
                      placeholder="Custom agent guidance…"
                    />
                  </label>
                </>
              )}

              {newPlugin.kind !== 'builtin_agent' && (
                <label>
                  API Key / Token (optional, stored securely)
                  <input
                    type="password"
                    className="jv-field"
                    value={newPlugin.secret}
                    onChange={(e) => setNewPlugin((n) => ({ ...n, secret: e.target.value }))}
                    placeholder="Bearer token or API key…"
                    autoComplete="off"
                  />
                </label>
              )}

              <button type="submit" className="jv-save-btn" disabled={Boolean(pluginBusy.__new__)}>
                {pluginBusy.__new__ ? 'Saving…' : 'Plug In & Save'}
              </button>
            </form>
          </aside>
        </div>
      )}
    </div>
  );
}

const CSS = `
.jv{
  --cv-bg:#08090c;
  --cv-ink:#f2efe9;
  --cv-dim:rgba(242,239,233,.62);
  --cv-faint:rgba(242,239,233,.22);
  --cv-glass:rgba(16,17,21,.62);
  --cv-line:rgba(242,239,233,.12);
  --cv-accent:#ffb48a;
  --bg:#08090c;--panel:var(--cv-glass);--line:var(--cv-line);--text:var(--cv-ink);--muted:var(--cv-dim);--acc:var(--cv-accent);
  position:fixed;inset:0;display:flex;flex-direction:column;overflow:hidden;color:var(--cv-ink);
  background:var(--cv-bg);
  font:13px/1.5 "Karla",system-ui,sans-serif;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased
}
.jv *{box-sizing:border-box}
.tension-canvas-wrap{position:fixed;inset:0;z-index:0}
.jv-top,.cv-hud-layer,.cv-bottom-dock,.jv-scrim{position:relative;z-index:2;pointer-events:none}
.jv-top *{pointer-events:auto}
.cv-hud-layer *{pointer-events:auto}
.cv-bottom-dock form,.cv-bottom-dock button,.cv-bottom-dock input{pointer-events:auto}
.jv-scrim *{pointer-events:auto}
.jv-top{display:flex;justify-content:space-between;align-items:center;padding:16px 22px;gap:12px;flex-wrap:wrap}
.cv-top-left{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.cv-pill{
  display:inline-flex;align-items:center;gap:7px;min-height:36px;padding:0 14px;border-radius:999px;
  background:var(--cv-glass);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
  border:1px solid var(--cv-line);color:var(--cv-ink);font-size:12px;font-weight:500;cursor:pointer;
  transition:border-color .18s,background .18s
}
.cv-pill:hover,.cv-pill.active{border-color:var(--cv-faint)}
.cv-brand-pill{cursor:default}
.cv-dim{color:var(--cv-dim);font-size:11px}
.jv-top-right{display:flex;align-items:center;gap:8px}
.jv-clock{display:flex;flex-direction:column;align-items:flex-end;margin-right:4px}
.jv-clock span{font-size:15px;font-weight:600;letter-spacing:.02em}
.jv-clock small{font-size:10px;color:var(--cv-dim);letter-spacing:.06em;text-transform:uppercase}
.jv-icon{
  width:36px;height:36px;border-radius:999px;display:grid;place-items:center;
  background:var(--cv-glass);backdrop-filter:blur(16px);border:1px solid var(--cv-line);
  color:var(--cv-ink);cursor:pointer;transition:border-color .18s
}
.jv-icon:hover{border-color:var(--cv-accent);color:var(--cv-accent)}
.jv-dot{width:7px;height:7px;border-radius:50%;background:var(--cv-accent);box-shadow:0 0 10px var(--cv-accent)}
.jv-listening .jv-dot{background:#3ee6ff;box-shadow:0 0 12px #3ee6ff;animation:jv-blink 1s ease-in-out infinite}
.jv-thinking .jv-dot{background:#ffc247;box-shadow:0 0 12px #ffc247;animation:jv-blink .6s ease-in-out infinite}
.jv-speaking .jv-dot{background:#ffb48a;box-shadow:0 0 14px #ffb48a}
.cv-hud-layer{flex:1;min-height:0;display:flex;justify-content:space-between;align-items:flex-start;padding:0 22px;gap:16px}
.cv-transcript-card{
  width:340px;max-height:54vh;display:flex;flex-direction:column;padding:12px 14px;border-radius:14px;
  background:var(--cv-glass);backdrop-filter:blur(22px) saturate(1.3);-webkit-backdrop-filter:blur(22px) saturate(1.3);
  border:1px solid var(--cv-line)
}
.cv-card-head{display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--cv-dim);margin-bottom:8px}
.cv-close-mini{background:none;border:none;color:var(--cv-dim);cursor:pointer;padding:2px}
.cv-panel{
  margin-left:auto;width:264px;padding:14px;border-radius:14px;display:flex;flex-direction:column;gap:12px;
  background:var(--cv-glass);backdrop-filter:blur(22px) saturate(1.3);-webkit-backdrop-filter:blur(22px) saturate(1.3);
  border:1px solid var(--cv-line)
}
.cv-panel-head{display:flex;justify-content:space-between;align-items:center}
.cv-eyebrow{font-size:10px;font-weight:500;letter-spacing:.1em;text-transform:uppercase;color:var(--cv-accent)}
.cv-auto-chip{
  padding:2px 8px;border-radius:999px;border:1px solid var(--cv-line);background:transparent;
  color:var(--cv-dim);font-size:10px;text-transform:uppercase;letter-spacing:.08em;cursor:pointer
}
.cv-auto-chip.on{border-color:var(--cv-accent);color:var(--cv-accent)}
.cv-weather-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.cv-weather-btn{
  min-height:34px;padding:0 9px;border-radius:8px;border:1px solid var(--cv-line);
  background:rgba(242,239,233,.04);color:var(--cv-ink);font-size:12px;display:flex;align-items:center;gap:7px;cursor:pointer
}
.cv-weather-btn.selected{background:var(--cv-ink);color:#08090c;border-color:var(--cv-ink);font-weight:600}
.cv-swatches{display:inline-flex;gap:2px}
.cv-swatches i{display:block;width:7px;height:7px;border-radius:50%}
.cv-slider-row{display:flex;flex-direction:column;gap:6px}
.cv-slider-meta{display:flex;justify-content:space-between;font-size:12px}
.cv-tnum{font-variant-numeric:tabular-nums;color:var(--cv-dim)}
.cv-range{width:100%;accent-color:var(--cv-ink);height:3px;cursor:pointer}
.cv-panel-actions{display:flex;flex-direction:column;gap:6px}
.cv-primary-btn{
  min-height:38px;border-radius:8px;border:none;background:var(--cv-accent);color:#08090c;
  font-size:12px;font-weight:600;display:inline-flex;align-items:center;justify-content:center;gap:6px;cursor:pointer
}
.cv-reset-btn{
  background:none;border:none;color:var(--cv-dim);font-size:11px;display:inline-flex;align-items:center;justify-content:center;gap:5px;cursor:pointer;padding:4px
}
.cv-quality-wrap{display:flex;flex-direction:column;gap:6px;padding-top:8px;border-top:1px solid var(--cv-line)}
.cv-quality-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.cv-q-btn{
  height:26px;border-radius:6px;border:1px solid var(--cv-line);background:transparent;
  color:var(--cv-dim);font-size:11px;text-transform:capitalize;cursor:pointer
}
.cv-q-btn.selected{background:var(--cv-ink);color:#08090c;border-color:var(--cv-ink);font-weight:600}
.cv-fps-line{font-size:11px;color:var(--cv-dim);font-variant-numeric:tabular-nums}
.cv-bottom-dock{display:flex;justify-content:space-between;align-items:flex-end;padding:14px 22px 20px;gap:20px;flex-wrap:wrap}
.cv-title-block{max-width:340px;display:flex;flex-direction:column;gap:6px}
.cv-day-eyebrow{font-size:12px;letter-spacing:.08em;color:var(--cv-dim)}
.cv-hero-title{
  margin:0;font-family:"Darker Grotesque",sans-serif;font-size:clamp(54px,7vw,92px);font-weight:800;
  line-height:.85;letter-spacing:-.035em;color:var(--cv-ink);text-shadow:0 2px 40px rgba(0,0,0,.45)
}
.cv-wasd{display:grid;grid-template-columns:repeat(3,34px);gap:4px;margin-top:4px}
.cv-wasd kbd{
  width:34px;height:34px;border-radius:8px;display:grid;place-items:center;
  background:var(--cv-glass);backdrop-filter:blur(10px);border:1px solid var(--cv-line);
  font-family:"Karla",sans-serif;font-size:13px;font-weight:600;color:var(--cv-ink)
}
.cv-hint-copy{margin:2px 0 0;font-size:12px;color:var(--cv-dim);line-height:1.45}
.jv-bar{
  flex:1;min-width:280px;max-width:520px;margin-left:auto;display:flex;align-items:center;gap:8px;
  padding:6px 8px 6px 10px;border-radius:999px;background:var(--cv-glass);
  backdrop-filter:blur(16px);border:1px solid var(--cv-line)
}
.jv-bar input{flex:1;background:none;border:none;outline:none;color:var(--cv-ink);font-size:13px;padding:6px 4px}
.jv-mic{
  width:36px;height:36px;border-radius:50%;border:1px solid var(--cv-line);
  background:rgba(242,239,233,.06);color:var(--cv-ink);display:grid;place-items:center;cursor:pointer
}
.jv-mic.on{border-color:#3ee6ff;color:#3ee6ff}
.cv-send-btn{
  width:36px;height:36px;border-radius:50%;border:none;background:var(--cv-accent);color:#08090c;
  display:grid;place-items:center;cursor:pointer
}
.cv-send-btn:disabled{opacity:.45;cursor:default}
.jv-log-body{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:8px;font-size:13px}
.jv-line{margin:0;line-height:1.45}
.jv-line b{display:block;font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--cv-accent);margin-bottom:2px}
.jv-hint{color:var(--cv-dim);font-size:12px;margin:0}
.jv-live{margin:8px 0 0;font-size:12px;color:var(--cv-accent)}
.jv-dot.off{background:#ff6b7a;box-shadow:0 0 10px #ff6b7a}
.cv-model-select{appearance:none;padding-right:12px;background:var(--cv-glass);color:var(--cv-ink)}
.cv-model-select option{background:#101115;color:#f2efe9}
.cv-card-head-actions{display:flex;align-items:center;gap:6px}
.cv-drawer-tabs{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding-bottom:8px;border-bottom:1px solid var(--cv-line)}
.cv-tab-btn{height:28px;border-radius:7px;border:1px solid var(--cv-line);background:transparent;color:var(--cv-dim);font-size:11px;font-weight:600;cursor:pointer}
.cv-tab-btn.selected{background:var(--cv-ink);color:#08090c;border-color:var(--cv-ink)}
.cv-ai-settings{display:flex;flex-direction:column;gap:10px}
.cv-field-col{display:flex;flex-direction:column;gap:4px}
.cv-field-col select,.cv-field-col textarea{width:100%;border-radius:8px;border:1px solid var(--cv-line);background:rgba(8,9,12,.65);color:var(--cv-ink);font:12px/1.4 "Karla",system-ui,sans-serif;padding:7px 9px}
.cv-ai-toggles{display:flex;gap:6px;flex-wrap:wrap}
.cv-help-note{margin:0;padding:8px 10px;border-radius:8px;background:rgba(242,239,233,.05);border:1px solid var(--cv-line);font-size:11px;color:var(--cv-dim);line-height:1.4}
.cv-bottom-clean{flex-direction:column;align-items:center;justify-content:flex-end;gap:10px;padding:12px 22px 20px}
.cv-bottom-clean .jv-bar{margin-left:0;width:min(620px,94vw)}
.cv-modes-bar{display:flex;gap:6px;flex-wrap:wrap;justify-content:center;pointer-events:auto}
.cv-mode-pill{padding:4px 12px;border-radius:999px;border:1px solid var(--cv-line);background:var(--cv-glass);backdrop-filter:blur(12px);color:var(--cv-dim);font-size:11px;font-weight:500;cursor:pointer;transition:all .15s}
.cv-mode-pill.selected{background:var(--cv-accent);color:#08090c;border-color:var(--cv-accent);font-weight:600}
.cv-chats-drawer{max-height:60vh}
.cv-search-wrap{display:flex;align-items:center;gap:6px;padding:6px 9px;border-radius:8px;border:1px solid var(--cv-line);background:rgba(8,9,12,.5);margin-bottom:8px;color:var(--cv-dim)}
.cv-search-wrap input{flex:1;background:none;border:none;outline:none;color:var(--cv-ink);font-size:12px}
.cv-saved-list{display:flex;flex-direction:column;gap:6px;overflow-y:auto}
.cv-saved-item{display:flex;align-items:center;gap:4px;padding:6px 8px;border-radius:8px;border:1px solid var(--cv-line);background:rgba(242,239,233,.03)}
.cv-saved-item.active{border-color:var(--cv-accent)}
.cv-saved-load{flex:1;min-width:0;text-align:left;background:none;border:none;color:var(--cv-ink);cursor:pointer;display:flex;flex-direction:column}
.cv-saved-load span{font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cv-saved-load small{font-size:10px;color:var(--cv-dim)}
.jv-clock small{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.15em}
.jv-icon{display:grid;place-items:center;width:44px;height:44px;border:1px solid var(--line);border-radius:10px;background:transparent;color:var(--text);cursor:pointer;transition:background .2s,border-color .2s}
.jv-icon:hover:not(:disabled){background:color-mix(in srgb,var(--acc) 14%,transparent);border-color:var(--acc)}
.jv-icon:disabled{opacity:.4;cursor:default}
.jv button:focus-visible,.jv input:focus-visible,.jv select:focus-visible,.jv textarea:focus-visible,.jv a:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.jv-stage{position:relative;flex:1;min-height:0;display:grid;grid-template-columns:minmax(240px,1fr) auto minmax(240px,1fr);gap:24px;align-items:center;padding:0 24px}
.jv-panel{align-self:stretch;margin:12px 0;display:flex;flex-direction:column;min-height:0;padding:16px 18px;border:1px solid var(--line);border-radius:14px;background:var(--panel);backdrop-filter:blur(6px);position:relative}
.jv-panel::before,.jv-panel::after{content:"";position:absolute;width:14px;height:14px;border-color:var(--acc);border-style:solid}
.jv-panel::before{top:-1px;left:-1px;border-width:2px 0 0 2px;border-top-left-radius:14px}
.jv-panel::after{bottom:-1px;right:-1px;border-width:0 2px 2px 0;border-bottom-right-radius:14px}
.jv-panel h2{margin:0 0 12px;font:600 12px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:.3em;text-transform:uppercase;color:var(--acc)}
.jv-log{max-height:calc(100vh - 190px)}
.jv-log-body{overflow-y:auto;display:flex;flex-direction:column;gap:12px;padding-right:6px;scrollbar-width:thin;scrollbar-color:var(--line) transparent}
.jv-line{margin:0;font-size:15px;line-height:1.55}
.jv-line b{display:block;font:600 11px/1.6 "Cascadia Mono",Consolas,monospace;letter-spacing:.2em;text-transform:uppercase;color:var(--muted)}
.jv-ultron b{color:var(--acc)}
.jv-system{color:#ffb4a8;font-size:13px}
.jv-hint{margin:0;color:var(--muted);font-size:14px}
.jv-dots{animation:jv-blink 1s steps(2) infinite}
.jv-sys{align-self:center;margin:0}
.jv-sub-h{margin-top:18px!important}
.jv-sys .jv-hint{grid-column:1/-1;text-align:left;white-space:normal;font-size:13px}
.jv-sys dl{display:grid;grid-template-columns:auto 1fr;gap:10px 14px;margin:0;font-size:14px}
.jv-sys dt{color:var(--muted);font:12px/1.6 "Cascadia Mono",Consolas,monospace;letter-spacing:.12em;text-transform:uppercase}
.jv-sys dd{margin:0;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.jv-sys-btn{padding:0;border:0;background:transparent;color:var(--acc);font:inherit;cursor:pointer;text-decoration:underline;text-underline-offset:3px}
.jv-sys-btn:hover{opacity:.85}
.jv-sev-row{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 10px}
.jv-sev{font:600 10px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:.08em;text-transform:uppercase;padding:4px 7px;border-radius:6px;border:1px solid currentColor;white-space:nowrap}
.jv-finds{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:7px;max-height:200px;overflow-y:auto;scrollbar-width:thin;scrollbar-color:var(--line) transparent}
.jv-find{display:grid;grid-template-columns:10px 1fr auto;align-items:center;gap:8px;font-size:12px}
.jv-find-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.jv-find-target{color:var(--muted);font:11px/1.4 "Cascadia Mono",Consolas,monospace;max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.jv-sev-dot{width:9px;height:9px;border-radius:50%;background:currentColor;box-shadow:0 0 8px currentColor}
.jv-sev-critical{color:#ff3b3b}
.jv-sev-high{color:#ff6b3d}
.jv-sev-medium{color:#ffb13d}
.jv-sev-low{color:#ffe14d}
.jv-sev-info{color:#8fb9c9}
.jv-core-wrap{display:flex;flex-direction:column;align-items:center;gap:14px}
.jv-core{position:relative;width:min(56vh,46vw,520px);aspect-ratio:1;padding:0;border:0;border-radius:50%;background:none;cursor:pointer}
.jv-rings{position:absolute;inset:0;width:100%;height:100%;fill:none;stroke:var(--acc);overflow:visible;filter:drop-shadow(0 0 6px color-mix(in srgb,var(--acc) 55%,transparent))}
.jv-rings g{transform-origin:200px 200px;will-change:transform}
.jv-canvas{position:absolute;inset:0;width:100%;height:100%}
.r1{animation:jv-rot 120s linear infinite}
.r2{animation:jv-rot 40s linear infinite reverse}
.r3{animation:jv-rot 70s linear infinite}
.r4{animation:jv-rot 22s linear infinite reverse}
.r5{animation:jv-rot 30s linear infinite}
.jv-spin{opacity:0;transition:opacity .3s}
.jv-thinking .jv-spin{opacity:1;animation:jv-rot 1.1s linear infinite}
.jv-thinking .r2,.jv-thinking .r4{animation-duration:6s}
.jv-idle .jv-rings{opacity:.12}
.jv-rings{transition:opacity .4s;opacity:.22}
.jv-status{display:flex;align-items:center;gap:10px;font:600 13px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:.35em;text-transform:uppercase;color:var(--acc)}
.jv-live{min-height:1.6em;max-width:min(560px,80vw);margin:0;text-align:center;font-size:17px;color:var(--text);opacity:.9}
.jv-dot{width:8px;height:8px;border-radius:50%;background:var(--acc);box-shadow:0 0 10px var(--acc)}
.jv-listening .jv-dot,.jv-speaking .jv-dot{animation:jv-blink 1.2s ease-in-out infinite}
.jv-bar{position:relative;display:flex;gap:10px;align-items:center;width:min(760px,calc(100% - 32px));margin:0 auto 22px;padding:8px;border:1px solid var(--line);border-radius:16px;background:var(--panel);backdrop-filter:blur(6px)}
.jv-bar input{flex:1;min-width:0;height:44px;padding:0 12px;border:0;background:transparent;color:var(--text);font:16px/1 inherit}
.jv-bar input::placeholder{color:var(--muted)}
.jv-bar input:focus-visible{outline:none}
.jv-bar:focus-within{border-color:var(--acc)}
.jv-mic{display:grid;place-items:center;width:48px;height:48px;border-radius:12px;border:1px solid var(--line);background:transparent;color:var(--muted);cursor:pointer;transition:all .2s}
.jv-mic.on{background:var(--acc);color:#001018;border-color:var(--acc);box-shadow:0 0 18px color-mix(in srgb,var(--acc) 60%,transparent)}
.jv-scrim{position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;justify-content:flex-end;z-index:10;animation:jv-fade .2s ease-out}
.jv-drawer{width:min(380px,100%);height:100%;overflow-y:auto;display:flex;flex-direction:column;gap:18px;padding:20px 22px;background:#061118;border-left:1px solid var(--line);animation:jv-slide .25s ease-out}
.jv-drawer-wide{width:min(500px,100%)}
.jv-drawer-head{display:flex;justify-content:space-between;align-items:center}
.jv-actions{width:min(520px,100%)}
.jv-actions ol{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px}
.jv-actions li{display:flex;flex-direction:column;gap:4px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;font-size:13px;line-height:1.45;color:var(--muted);overflow-wrap:anywhere}
.jv-actions li div{display:flex;justify-content:space-between;gap:8px}
.jv-actions b{color:var(--acc);font-weight:600}
.jv-actions time{font-size:12px}
.jv-actions code{font:12px/1.4 "Cascadia Mono",Consolas,monospace;color:var(--text,#cfe)}
.jv-drawer h2{margin:0;font:600 13px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:.3em;text-transform:uppercase;color:var(--acc)}
.jv-drawer label,.jv-drawer fieldset{display:flex;flex-direction:column;gap:8px;margin:0;padding:0;border:0;font-size:14px;color:var(--muted)}
.jv-drawer legend{margin-bottom:8px}
.jv-drawer output{float:right;color:var(--text)}
.jv-drawer select,.jv-drawer label>input:not([type]){height:44px;padding:0 10px;border:1px solid var(--line);border-radius:10px;background:#0a1a22;color:var(--text);font-size:15px}
.jv-drawer input[type=range]{accent-color:var(--acc);height:28px}
.jv-check{flex-direction:row!important;align-items:center;gap:12px!important;min-height:44px;color:var(--text)!important}
.jv-check input{width:20px;height:20px;accent-color:var(--acc)}
.jv-swatches{display:flex;gap:12px}
.jv-swatches button{width:44px;height:44px;border-radius:50%;border:2px solid transparent;background:var(--sw);cursor:pointer;box-shadow:0 0 12px color-mix(in srgb,var(--sw) 50%,transparent)}
.jv-swatches button.on{border-color:#fff}
.jv-reset{height:44px;border:1px solid var(--line);border-radius:10px;background:transparent;color:var(--muted);cursor:pointer}
.jv-reset:hover{color:var(--text);border-color:var(--acc)}
.jv-section{display:flex;flex-direction:column;gap:12px;padding-top:6px;border-top:1px solid var(--line)}
.jv-section-head{display:flex;justify-content:space-between;align-items:center;gap:8px}
.jv-section h3{margin:0;font:600 12px/1.2 "Cascadia Mono",Consolas,monospace;letter-spacing:.2em;text-transform:uppercase;color:var(--acc)}
.jv-subhead{font:600 11px/1.2 "Cascadia Mono",Consolas,monospace;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-top:4px}
.jv-providers{display:flex;flex-direction:column;gap:10px}
.jv-card{display:flex;flex-direction:column;gap:8px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:rgba(10,26,34,.75)}
.jv-card-top{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.jv-card-top strong{display:block;font-size:14px;color:var(--text)}
.jv-slug{font:400 12px/1 "Cascadia Mono",Consolas,monospace;color:var(--acc)}
.jv-card-meta{display:block;font:11px/1.35 "Cascadia Mono",Consolas,monospace;color:var(--muted);margin-top:2px;overflow-wrap:anywhere}
.jv-card-desc{margin:0;font-size:13px;color:var(--muted);line-height:1.4}
.jv-card-code{font:11px/1.35 "Cascadia Mono",Consolas,monospace;color:var(--text);opacity:.85;overflow-wrap:anywhere}
.jv-card-actions{display:flex;align-items:center;gap:8px;flex-shrink:0}
.jv-badge{font:600 10px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:.08em;text-transform:uppercase;padding:4px 7px;border-radius:6px;border:1px solid currentColor;white-space:nowrap}
.jv-badge-ok{color:#3dffa8}
.jv-badge-warn{color:#ffc247}
.jv-badge-off{color:var(--muted)}
.jv-link{font-size:12px;color:var(--acc);text-decoration:underline;text-underline-offset:2px;white-space:nowrap}
.jv-card-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.jv-field{width:100%;min-width:0;flex:1;height:38px;padding:0 10px;border:1px solid var(--line);border-radius:8px;background:#0a1a22;color:var(--text);font-size:13px}
.jv-textarea{height:auto;padding:8px 10px;resize:vertical;font-family:inherit}
.jv-row-2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.jv-mini-btn{display:inline-flex;align-items:center;gap:6px;height:38px;padding:0 12px;border:1px solid var(--line);border-radius:8px;background:color-mix(in srgb,var(--acc) 10%,transparent);color:var(--text);font-size:12px;font-weight:600;cursor:pointer;white-space:nowrap}
.jv-mini-btn:hover:not(:disabled){border-color:var(--acc);background:color-mix(in srgb,var(--acc) 20%,transparent)}
.jv-mini-btn:disabled{opacity:.45;cursor:default}
.jv-danger-btn{color:#ff6b7a;background:rgba(255,42,31,.08)}
.jv-danger-btn:hover:not(:disabled){border-color:#ff4d5e;background:rgba(255,42,31,.2)}
.jv-save-btn{height:42px;border:1px solid var(--acc);border-radius:10px;background:color-mix(in srgb,var(--acc) 22%,transparent);color:var(--text);font-size:14px;font-weight:600;cursor:pointer}
.jv-save-btn:hover:not(:disabled){background:color-mix(in srgb,var(--acc) 32%,transparent)}
.jv-save-btn:disabled{opacity:.5;cursor:default}
.jv-toggle{display:inline-flex!important;flex-direction:row!important;align-items:center;gap:8px!important;margin-right:auto;color:var(--text)!important;font-size:13px!important;cursor:pointer}
.jv-toggle input{width:17px;height:17px;accent-color:var(--acc)}
.jv-fb{margin:0;font-size:12px;line-height:1.4;overflow-wrap:anywhere}
.jv-fb.ok{color:#3dffa8}
.jv-fb.err,.jv-err{margin:0;font-size:12px;color:#ff6b7a;line-height:1.4}
.jv-tools-list{margin-top:4px;font:11px/1.4 "Cascadia Mono",Consolas,monospace;color:var(--muted)}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
@keyframes jv-rot{to{transform:rotate(360deg)}}
@keyframes jv-blink{50%{opacity:.35}}
@keyframes jv-fade{from{opacity:0}}
@keyframes jv-slide{from{transform:translateX(30px);opacity:0}}
@media (max-width:1023px){
  .jv-stage{grid-template-columns:1fr;grid-template-rows:auto 1fr;padding:0 16px;gap:8px}
  .jv-sys{display:none}
  .jv-log{order:2;max-height:28vh;margin:0}
  .jv-core{width:min(70vw,46vh)}
  .jv-clock{display:none}
}
@media (prefers-reduced-motion:reduce){
  .jv-rings g,.jv-dots,.jv-dot{animation:none!important}
  .jv-scrim,.jv-drawer{animation:none}
}
`;
