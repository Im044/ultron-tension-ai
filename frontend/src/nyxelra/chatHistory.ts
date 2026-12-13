export type AssistantModeId = 'general' | 'coding' | 'research' | 'writing' | 'automation';

export interface AssistantMode {
  readonly id: AssistantModeId;
  readonly label: string;
  readonly promptHint: string;
}

export const ASSISTANT_MODES: readonly AssistantMode[] = [
  {
    id: 'general',
    label: 'General',
    promptHint: 'Be versatile, clear, and practical for everyday questions and tasks.',
  },
  {
    id: 'coding',
    label: 'Coding',
    promptHint: 'Focus on clean, production-grade code, debugging, edge cases, and concise technical explanations.',
  },
  {
    id: 'research',
    label: 'Research',
    promptHint: 'Synthesize findings methodically, compare trade-offs, and highlight key facts and caveats.',
  },
  {
    id: 'writing',
    label: 'Writing',
    promptHint: 'Write polished, natural, well-structured prose tailored to the user’s tone and audience.',
  },
  {
    id: 'automation',
    label: 'Automation',
    promptHint: 'Provide actionable system, CLI, workflow, and PC-control steps safely and deterministically.',
  },
];

export interface SavedLine {
  readonly role: 'user' | 'nyxelra' | 'system';
  readonly text: string;
}

export interface SavedChat {
  readonly id: string;
  readonly title: string;
  readonly mode: AssistantModeId;
  readonly updatedAt: string;
  readonly lines: readonly SavedLine[];
}

const STORAGE_KEY = 'nyxelra.chats.v2';

export function loadSavedChats(): SavedChat[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as SavedChat[]) : [];
  } catch {
    return [];
  }
}

export function upsertSavedChat(
  id: string,
  mode: AssistantModeId,
  lines: readonly { role: string; text: string }[]
): SavedChat[] {
  if (lines.length === 0) return loadSavedChats();
  const normalized: SavedLine[] = lines.map((l) => ({
    role: l.role === 'user' ? 'user' : l.role === 'system' ? 'system' : 'nyxelra',
    text: l.text,
  }));
  const firstUser = normalized.find((l) => l.role === 'user')?.text.trim() || 'Nyxelra Conversation';
  const title = firstUser.slice(0, 52) + (firstUser.length > 52 ? '…' : '');
  const next: SavedChat = {
    id,
    title,
    mode,
    updatedAt: new Date().toISOString(),
    lines: normalized,
  };
  const existing = loadSavedChats().filter((c) => c.id !== id);
  const updated = [next, ...existing].slice(0, 40);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage quota errors
  }
  return updated;
}

export function deleteSavedChat(id: string): SavedChat[] {
  const updated = loadSavedChats().filter((c) => c.id !== id);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore
  }
  return updated;
}

export function exportChatMarkdown(chat: SavedChat): void {
  const md = [
    `# ${chat.title}`,
    `- **Mode**: ${chat.mode}`,
    `- **Updated**: ${chat.updatedAt}`,
    '',
    ...chat.lines.map((l) => `### ${l.role === 'user' ? 'You' : l.role === 'nyxelra' ? 'Nyxelra' : 'System'}\n\n${l.text}\n`),
  ].join('\n');
  triggerDownload(md, `nyxelra-${chat.id}.md`, 'text/markdown;charset=utf-8');
}

export function exportChatJson(chat: SavedChat): void {
  triggerDownload(JSON.stringify(chat, null, 2), `nyxelra-${chat.id}.json`, 'application/json;charset=utf-8');
}

function triggerDownload(content: string, filename: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
