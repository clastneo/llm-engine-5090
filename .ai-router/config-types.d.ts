/** AI Router configuration. API tokens belong in VS Code SecretStorage, never here. */
export interface RouterConfig {
  version: 1;
  concurrency?: number;
  maxOutputTokens?: number;
  callTimeoutMs?: number;
  history?: { /** Context sent to the model; full originals stay in SQLite. */ maxContextChars?: number; recentMessages?: number };
  /** Local code context index. It keeps unencrypted copies of indexed files in .ai-router. */
  context?: {
    /** Default true. False disables search and injection, and chat behaves as before. */
    enabled?: boolean;
    /** 1..200000. Files walked before the index stops for this refresh. */
    maxFiles?: number;
    /** 1024..67108864. Files above this size are skipped, not chunked. */
    maxFileBytes?: number;
    /** 200..20000. Largest chunk the index stores. */
    maxChunkChars?: number;
    /** 1..100. Search hits requested per chat turn. */
    maxResults?: number;
    /** 0..86400. Shortest gap between refreshes triggered by file saves. */
    refreshSeconds?: number;
    /** Up to 256 directory or file names excluded by exact segment name. */
    exclude?: string[];
  };
  /**
   * Vendor harness capture. The store keeps unencrypted copies of the captured instructions
   * in .ai-router, and the CLI subcommands work regardless of `enabled`.
   */
  harness?: {
    /** Default false. Capture stays a manual, explicit action: nothing is captured automatically. */
    enabled?: boolean;
    /** Only 'manual' is implemented; any other value fails validation instead of being ignored. */
    capture?: 'manual';
    /** Default 'auto'. 'off' still captures and reports, but never supplies the composed file. */
    supply?: 'auto' | 'off';
    /** Default 'AGENTS.md'. Workspace-relative project layer; unsafe paths fail validation. */
    projectFile?: string;
    /** 1000..200000. Composed-file budget; only the project layer is truncated. */
    maxChars?: number;
  };
  /**
   * Agent skill corpus. Roots point outside the workspace (for example `~/.agents/skills`),
   * and the store keeps unencrypted copies of their SKILL.md files in .ai-router.
   */
  agentSkills?: {
    /** Default false. Nothing is read and nothing is injected until a refresh runs. */
    enabled?: boolean;
    /** Up to 16 absolute paths or `~`-prefixed paths. Relative paths and `..` fail validation. */
    roots?: string[];
    /** 1..20000. Skills walked before a refresh stops; the rest keep their previous rows. */
    maxFiles?: number;
    /** 1000..100000. Character budget of the catalog built from the stored descriptions. */
    maxCatalogChars?: number;
    /** 1..100. Minimum deterministic score a skill needs to be selected for a prompt. */
    minScore?: number;
  };
  /**
   * VS Code language model provider (roadmap Phase 6). Off by default: while it is off, no
   * model appears in the chat picker and the engine refuses `/lm/chat`. The chat body of a
   * request is sent to the chosen tool's own provider, so `tools` is an explicit opt-in.
   */
  lmProvider?: {
    /** Default false. False unregisters the provider, so the picker group disappears. */
    enabled?: boolean;
    /** Up to 16 IDs of tools that exist in `tools` and are enabled. A tool without its API token is left out. */
    tools?: string[];
    /** 5000..600000. Per-request deadline for one chat turn. */
    timeoutMs?: number;
    /** 128..32000. Output limit for a turn that carries none; `tools[].maxOutputTokens` overrides it. */
    maxOutputTokens?: number;
  };
  routing?: { coordinator: string; specialist: string; learning?: { enabled?: boolean; minSamples?: number; windowSize?: number; failureThreshold?: number } };
  roleRoutes?: Partial<Record<'route'|'answer'|'plan'|'execute'|'critique'|'synthesize'|'propose'|'vote', string[]>>;
  tools: ToolConfig[];
}
export interface ToolConfig {
  id: string;
  kind: 'codex-cli'|'claude-cli'|'opencode-cli'|'openai'|'anthropic'|'gemini'|'openai-compatible'|'worker'|'demo';
  model?: 'gpt-6-astra'|'opencode-go/deepseek-v4.1-flash'|(string & {});
  modelEnv?: string;
  apiKeyEnv?: string;
  baseUrl?: string;
  command?: string;
  args?: string[];
  cwd?: string;
  enabled?: boolean;
  concurrency?: number;
  /** Scheduler's context ceiling, including requested output. */
  contextTokens?: number;
  /** Overrides global output default. Codex CLI treats this as a prompt request, not a hard generation cap. */
  maxOutputTokens?: number;
  /** Provider/model-specific. Unsupported choices may be rejected by the provider. */
  effort?: 'none'|'minimal'|'low'|'medium'|'high'|'xhigh'|'max'|'ultra';
  quality: number;
  skills?: Partial<Record<'general'|'code'|'analysis'|'writing', number>>;
  latencyMs?: number;
  /**
   * Default false. Supplies the composed project layer to a tool whose vendor instructions
   * cannot be captured: claude-cli (append), opencode-cli with cli.prewarm (request system
   * field) and the HTTP kinds. An unsupported kind, or opencode-cli without prewarm, fails
   * validation instead of doing nothing.
   */
  projectLayer?: boolean;
  /**
   * Default false. Lets this connection receive image attachments from the chat composer.
   * Only the HTTP kinds (openai, anthropic, gemini, openai-compatible) may set it; any other
   * kind fails validation instead of dropping the image silently. Whether the model behind
   * the connection actually reads images is yours to verify — the router cannot tell.
   */
  supportsImages?: boolean;
  pricing?: { inputPerMillion: number; outputPerMillion: number };
  invocationBudgetUsd?: number;
  cli?: { access?: 'read-only'|'workspace-write'; prewarm?: boolean; maxTurns?: number; maxBudgetUsd?: number; allowedCommands?: string[]; variant?: string; authMode?: 'login'|'api-key'|'bearer'; apiFormat?: 'responses'|'openai-chat'|'anthropic' };
}
