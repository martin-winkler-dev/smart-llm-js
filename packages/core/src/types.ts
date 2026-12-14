// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import type { Bucket, LimiterError } from 'smart-limit';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Outcome of every call; only factories throw TypeError for invalid options. All other calls return Result. */
export type Result<T, E> = { ok: true; data: T } | { ok: false; error: E };

/** Role of chat message: system, developer, user, assistant, or tool. */
export type LlmRole = 'system' | 'developer' | 'user' | 'assistant' | 'tool';

/** Text part of message in OpenAI format. */
export type LlmTextPart = { type: 'text'; text: string };

/**
 * **Image part of message**: OpenAI image part, valid only in user messages.
 *
 * - `url`: base64 data URL (e.g. data:image/png;base64,...); other URLs rejected for cross-provider compatibility
 * - `detail`: optional detail level (auto, low, high) forwarded where supported
 */
export type LlmImagePart = {
    type: 'image_url';
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    image_url: { url: string; detail?: 'auto' | 'low' | 'high' };
};

/** Part of message: text, or image in user message. */
export type LlmContentPart = LlmTextPart | LlmImagePart;

/**
 * **Chat message**: message in OpenAI format within conversation history.
 *
 * - `assistant`: prior completion; content may be null with tool_calls; reasoning preserved where required
 * - `tool`: result of tool call tool_call_id, as text
 */
export type LlmMessage =
    | { role: 'system' | 'developer' | 'user'; content: string | LlmContentPart[] }
    | {
          role: 'assistant';
          content: string | LlmTextPart[] | null;
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          tool_calls?: LlmToolCall[];
          reasoning?: string;
      }
    | {
          role: 'tool';
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          tool_call_id: string;
          content: string | LlmTextPart[];
      };

/**
 * **Tool declaration**: function model may call (OpenAI tools entry).
 *
 * - `name`: up to 64 characters (letters, digits, _, -); validated to prevent provider HTTP 400
 * - `parameters`: JSON Schema of arguments; strict forwarded where supported
 */
export type LlmTool = {
    type: 'function';
    function: { name: string; description?: string; parameters?: LlmJsonSchema; strict?: boolean | null };
};

/** Which tools model may call: auto, none, required, or named function. */
export type LlmToolChoice = 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };

/**
 * **Tool call**: function invocation in assistant message.
 *
 * - `id`: provider call ID or generated call_ ID
 * - `function.arguments`: arguments as JSON text
 * - `extra_content`: provider metadata passed back in history (e.g. Gemini thought signature)
 */
export type LlmToolCall = {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
    // biome-ignore lint/style/useNamingConvention: OpenAI-compatible field name
    extra_content?: Record<string, unknown>;
};

/**
 * **JSON Schema of answer**: plain object schema for structured outputs.
 *
 * - supports common subset: type, properties, required, items, enum, description, additionalProperties, anyOf
 * - answers checked against these keywords; unverified keywords passed through
 */
export type LlmJsonSchema = { [key: string]: unknown };

/**
 * **Answer format**: OpenAI response_format specification.
 *
 * - `json_schema`: JSON matching json_schema.schema; delivered natively or via prompt injection
 * - `json_object`: arbitrary JSON object; text: plain text (default)
 */
export type LlmResponseFormat =
    | { type: 'text' }
    | { type: 'json_object' }
    | {
          type: 'json_schema';
          // biome-ignore lint/style/useNamingConvention: OpenAI field name
          json_schema: { name: string; schema?: LlmJsonSchema; description?: string; strict?: boolean | null };
      };

/**
 * **Reasoning effort**: OpenAI reasoning_effort, lowest first.
 *
 * - `none`: turns reasoning off where supported
 * - mapped to nearest declared level in model capabilities; sent as is without levels
 */
export type LlmReasoningEffort = 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/**
 * **Request payload**: subset of OpenAI chat completion body plus web_search and batch.
 *
 * - `model`: configured model name routing call to designated provider
 * - `max_tokens` and `max_completion_tokens`: mutually exclusive output limit
 * - `web_search`, `batch`, `reasoning_effort`: override model defaults; unsupported flags fail with unsupported
 * - `tools` and `tool_choice`: function calling definitions and selection policy
 */
export type LlmRequest<M extends string = string> = {
    model: M;
    messages: LlmMessage[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    response_format?: LlmResponseFormat;
    temperature?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    top_p?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_tokens?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_completion_tokens?: number;
    seed?: number;
    stop?: string | string[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    reasoning_effort?: LlmReasoningEffort;
    // biome-ignore lint/style/useNamingConvention: same style as the OpenAI fields
    web_search?: boolean;
    tools?: LlmTool[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    tool_choice?: LlmToolChoice;
    batch?: boolean;
};

/**
 * **Request defaults**: sampling parameters and output limit applied across calls.
 *
 * - includes temperature, top_p, max_tokens, max_completion_tokens, seed, and stop
 * - capabilities and per-call options disallowed in defaults
 */
export type LlmDefaults = Pick<
    LlmRequest,
    'temperature' | 'top_p' | 'max_tokens' | 'max_completion_tokens' | 'seed' | 'stop'
>;

/** Per-call options including abort signal and provider-specific extra parameters. */
export type LlmCallOptions = { signal?: AbortSignal; extra?: Record<string, unknown> };

// -------------------------------------------------------------------
// --- 1.1 Answers and Errors
// -------------------------------------------------------------------

/** Token counts as reported; null when unreported; outputTokens excludes reasoning tokens. */
export type LlmUsage = { inputTokens: number | null; outputTokens: number | null; reasoningTokens: number | null };

/** Web citation grounding model completion. */
export type LlmSource = { url: string; title?: string };

/**
 * **Applied call settings**: parameters sent to provider after merging defaults and capabilities.
 *
 * - `name`, `provider`, `model`: configured names and provider model identifier
 * - `max_tokens`: resolved output limit (folds max_completion_tokens)
 * - `reasoning_effort`: mapped to supported model levels
 * - `jsonMode`: applied JSON schema delivery mode
 * - `tools`: declared tool names; extra: merged provider options
 */
export type LlmSettings = {
    name: string;
    provider: string;
    model: string;
    temperature?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    top_p?: number;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    max_tokens?: number;
    seed?: number;
    stop?: string | string[];
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    reasoning_effort?: LlmReasoningEffort;
    // biome-ignore lint/style/useNamingConvention: OpenAI field name
    tool_choice?: LlmToolChoice;
    // biome-ignore lint/style/useNamingConvention: same style as the OpenAI fields
    web_search?: true;
    batch?: true;
    jsonMode?: LlmJsonMode;
    tools?: string[];
    extra?: Record<string, unknown>;
};

/**
 * **Answer of request**: completion text, parsed JSON, reasoning, tool calls, and metadata.
 *
 * - `text`: answer text; json: parsed and checked answer for JSON response_format
 * - `reasoning`: reasoning text returned by provider
 * - `toolCalls`: tool calls from model (omits json)
 * - `settings`: applied call settings; attempts: total provider calls including retries
 */
export type LlmOutput = {
    text: string;
    json?: unknown;
    reasoning?: string;
    sources?: LlmSource[];
    toolCalls?: LlmToolCall[];
    name: string;
    provider: string;
    model: string;
    usage: LlmUsage;
    finishReason: string | null;
    ms: number;
    settings: LlmSettings;
    attempts: number;
};

/**
 * **Unusable answer of failed call**: LlmOutput of last attempt carried on LlmError.
 *
 * - `json`: parsed answer when answer was JSON but failed schema check
 * - `finishReason`: finish reason reported with error, or null
 */
export type LlmAnswer = Omit<LlmOutput, 'settings' | 'attempts'>;

/**
 * **Embedding task**: intended use of embedding vectors.
 *
 * - `document`: search corpus texts; query: search query (asymmetric pair)
 * - `similarity`, `classification`, `clustering`: symmetric comparison tasks
 */
export type LlmEmbedTask = 'query' | 'document' | 'similarity' | 'classification' | 'clustering';

/** Text to embed: string, or text with title for document task. */
export type LlmEmbedInput = string | { text: string; title?: string };

/** Embedding request for one or more text inputs. */
export type LlmEmbedRequest<M extends string = string> = {
    model: M;
    input: string | readonly LlmEmbedInput[];
    task?: LlmEmbedTask;
    dimensions?: number;
};

/** Embedding vectors, token usage, and execution statistics in input order. */
export type LlmEmbedOutput = {
    embeddings: number[][];
    name: string;
    provider: string;
    model: string;
    usage: { inputTokens: number | null };
    ms: number;
    calls: number;
    attempts: number;
};

/**
 * **Error codes**: categories of LLM call failures.
 *
 * - `rate_limited`, `timeout`, `network`, `http`, `aborted`: transport and rate limit errors
 * - `blocked`, `truncated`, `invalid_json`: unusable completion responses
 * - `unsupported`: model lacks capability requested
 * - `invalid_request`: malformed request or options
 * - `limiter`: queue wait or quota refusal, or halted queue (`maxWaitMs`, stop) with last provider error as `cause`
 * - `unexpected`: uncaught exception
 */
export type LlmErrorCode =
    | 'rate_limited'
    | 'timeout'
    | 'network'
    | 'http'
    | 'aborted'
    | 'blocked'
    | 'truncated'
    | 'invalid_json'
    | 'unsupported'
    | 'invalid_request'
    | 'limiter'
    | 'unexpected';

/**
 * **Failed call**: structured error details from LLM operation.
 *
 * - `code`, `message`, `retryable`: failure classification and retry guidance
 * - `output`: unusable answer details when completion arrived
 * - `settings`, `attempts`: applied settings and attempt count
 * - `cause`: last provider error (without `output`) when queue halted after attempt (`limiterCode`
 *   `MAX_WAIT_EXCEEDED` or `STOPPED`)
 */
export type LlmError = {
    code: LlmErrorCode;
    message: string;
    retryable: boolean;
    status?: number;
    retryAfterMs?: number;
    limiterCode?: string;
    text?: string;
    model?: string;
    usage?: LlmUsage;
    ms?: number;
    name?: string;
    provider?: string;
    output?: LlmAnswer;
    settings?: LlmSettings;
    attempts?: number;
    cause?: LlmError;
};

// -------------------------------------------------------------------
// --- 1.2 Providers
// -------------------------------------------------------------------

/**
 * **JSON schema delivery mode**: how JSON response_format reaches model.
 *
 * - `native`: schema in provider setting read by model (Gemini, OpenAI)
 * - `strict`: strict schema with required properties and nullable optionals (Groq)
 * - `grammar`: decoding constraint alongside system prompt schema instruction (Ollama)
 * - `prompt`: prompt-injected schema instruction only; no schema sent to provider (DeepSeek)
 * - all modes: answer verified against schema; mismatch fails as `invalid_json` without retry
 */
export type LlmJsonMode = 'native' | 'strict' | 'grammar' | 'prompt';

/** Provider adapter capabilities; omitted members are treated as unsupported. */
export type LlmProviderSupport = {
    images?: true;
    tools?: true;
    webSearch?: true;
    reasoning?: true;
    batch?: true;
    json?: LlmJsonMode;
    embeddings?: true;
};

/** Declared model capabilities and default behaviors. */
export type LlmModelCapabilities = {
    images?: boolean;
    tools?: boolean;
    json?: boolean | LlmJsonMode;
    webSearch?: { supported: boolean; default?: boolean };
    batch?: { supported: boolean; default?: boolean };
    reasoning?: { supported: boolean; default?: LlmReasoningEffort; levels?: readonly LlmReasoningEffort[] };
    embeddings?: boolean | { supported: boolean; maxInputs?: number };
};

/** Resolved model capabilities with populated defaults and adapter validation applied. */
export type LlmCapabilities = {
    images: boolean;
    tools: boolean;
    json: LlmJsonMode | false;
    webSearch: { supported: boolean; default: boolean };
    batch: { supported: boolean; default: boolean };
    reasoning: { supported: boolean; default?: LlmReasoningEffort; levels?: readonly LlmReasoningEffort[] };
    embeddings: { supported: boolean; maxInputs: number };
};

/** Normalized request payload prepared for a provider adapter. */
export type LlmProviderRequest = Omit<LlmRequest, 'max_completion_tokens'>;

/** Raw completion returned by provider adapter before core metadata enrichment. */
export type LlmProviderOutput = Omit<LlmOutput, 'json' | 'name' | 'provider' | 'settings' | 'attempts'>;

/** Failure returned by provider adapter with optional raw output before core metadata enrichment. */
export type LlmProviderError = Omit<LlmError, 'output' | 'settings' | 'attempts'> & { output?: LlmProviderOutput };

/** Embedding request payload prepared for provider adapter. */
export type LlmProviderEmbedRequest = {
    model: string;
    input: { text: string; title?: string }[];
    task?: LlmEmbedTask;
    dimensions?: number;
};

/** Embedding vectors and usage returned by provider adapter. */
export type LlmProviderEmbedOutput = {
    embeddings: number[][];
    model: string;
    usage: { inputTokens: number | null };
    ms: number;
};

/** Model metadata returned by provider model listing API. */
export type LlmModelInfo = { id: string; displayName?: string; inputTokenLimit?: number; outputTokenLimit?: number };

/**
 * **Provider adapter interface**: connects core orchestration to underlying LLM API.
 *
 * - `generate`: performs single API call, returning result without retries
 * - `supports`: declares features and JSON modes supported by provider
 * - `validateExtra`/`mergeExtra`: validates and merges layered extra options
 * - `embed`: performs single embedding API call for up to maxEmbedInputs texts
 */
export type LlmProvider = {
    readonly name: string;
    readonly supports: LlmProviderSupport;
    generate(
        request: LlmProviderRequest,
        options: { signal: AbortSignal; extra: Record<string, unknown> },
    ): Promise<Result<LlmProviderOutput, LlmProviderError>>;
    listModels?(options?: { signal?: AbortSignal }): Promise<Result<LlmModelInfo[], LlmError>>;
    validateExtra?(extra: Record<string, unknown>, option: string): void;
    mergeExtra?(layers: Record<string, unknown>[]): Record<string, unknown>;
    embed?(
        request: LlmProviderEmbedRequest,
        options: { signal: AbortSignal },
    ): Promise<Result<LlmProviderEmbedOutput, LlmProviderError>>;
    readonly maxEmbedInputs?: number;
};

// -------------------------------------------------------------------
// --- 1.3 Configuration
// -------------------------------------------------------------------

/**
 * **Rate and concurrency limits**: smart-limit bucket configurations.
 *
 * - `sharedLimits`: shared across all models of provider (e.g. account-wide quotas)
 * - `modelLimits`: independent bucket limits per model
 * - `concurrency`, `rps`, `rpm`, `rpd`, `tpm`, `tpd`, `intervalMs`: built-in rate bucket shortcuts
 * - `buckets`: custom smart-limit Bucket instances
 */
export type LlmLimits = {
    concurrency?: number;
    rps?: number;
    rpm?: number;
    rpd?: number;
    tpm?: number;
    tpd?: number;
    intervalMs?: number;
    buckets?: readonly Bucket[];
};

/**
 * **Queue retry and wait options**: retry and timeout configuration for smart-limit queues.
 *
 * - `maxRetries`: maximum retry attempts on transient failures (default 4)
 * - `retryDelayMs` and `maxRetryDelayMs`: exponential backoff range
 * - `maxWaitMs`: maximum wait time for bucket space, lock release, or retry; `Infinity` for no wait limit
 */
export type LlmLimiterOptions = {
    maxRetries?: number;
    retryDelayMs?: number;
    maxRetryDelayMs?: number;
    maxWaitMs?: number;
};

/** Model-specific configuration for provider ID, defaults, limits, and capabilities. */
export type LlmModelSpec = {
    model: string;
    defaults?: LlmDefaults;
    modelLimits?: LlmLimits;
    charsPerToken?: number;
    capabilities?: LlmModelCapabilities;
    extra?: Record<string, unknown>;
};

/** Provider configuration: adapter instance, shared limits, defaults, and model mappings. */
export type LlmProviderSpec = {
    adapter: LlmProvider;
    defaults?: LlmDefaults;
    sharedLimits?: LlmLimits;
    charsPerToken?: number;
    extra?: Record<string, unknown>;
    models: Readonly<Record<string, string | LlmModelSpec>>;
};

/** Root configuration for `createLlm`. */
export type LlmConfig = {
    defaults?: LlmDefaults;
    limiterOptions?: LlmLimiterOptions;
    charsPerToken?: number;
    providers: Readonly<Record<string, LlmProviderSpec>>;
};

/** Extracts configured model names from configuration type. */
export type LlmModelNames<C extends LlmConfig> = {
    [P in keyof C['providers']]: keyof C['providers'][P]['models'] & string;
}[keyof C['providers']];

/** Resolved model metadata and capabilities. */
export type LlmModel = { name: string; provider: string; model: string; capabilities: LlmCapabilities };

/** Valid input formats for model shortcut functions: text string, content parts, or messages. */
export type LlmModelInput = string | readonly LlmContentPart[] | readonly LlmMessage[];

/** Request fields and call options for model shortcut calls; `undefined` preserves defaults. */
export type LlmModelOptions = {
    [K in keyof (Omit<LlmRequest, 'model' | 'messages'> & LlmCallOptions)]?:
        | (Omit<LlmRequest, 'model' | 'messages'> & LlmCallOptions)[K]
        | undefined;
};

/**
 * **Model shortcut function**: direct callable interface for configured model (e.g. llm.flash(input, options)).
 *
 * - routes input and options to generate with fixed model binding
 * - unbound function independent of this context
 * - never throws or rejects; invalid input fails with invalid_request
 */
export type LlmModelCall = (input: LlmModelInput, options?: LlmModelOptions) => Promise<Result<LlmOutput, LlmError>>;

/** Disallowed model names reserved by Llm instance methods and Object prototype. */
export type LlmReservedName =
    | 'generate'
    | 'embed'
    | 'models'
    | 'listModels'
    | 'then'
    | 'toJSON'
    | '__proto__'
    // biome-ignore lint/complexity/noBannedTypes: Object represents Object.prototype member names
    | keyof Object;

/** Multi-provider LLM instance with rate limits and model shortcut functions. */
export type Llm<M extends string> = {
    generate(request: LlmRequest<M>, options?: LlmCallOptions): Promise<Result<LlmOutput, LlmError>>;
    embed(request: LlmEmbedRequest<M>, options?: { signal?: AbortSignal }): Promise<Result<LlmEmbedOutput, LlmError>>;
    readonly models: readonly LlmModel[];
    listModels(provider: string, options?: { signal?: AbortSignal }): Promise<Result<LlmModelInfo[], LlmError>>;
} & { readonly [K in Exclude<M, LlmReservedName>]: LlmModelCall };

// -------------------------------------------------------------------
// --- 1.4 Pull Worker
// -------------------------------------------------------------------

/** Kind of requests a pull worker processes. */
export type LlmWorkerKind = 'generate' | 'embed';

/** Operational state of a pull worker. */
export type LlmWorkerState = 'idle' | 'running' | 'backoff' | 'probing' | 'stopping' | 'stopped' | 'halted';

/** Lifecycle mode of a pull worker. */
export type LlmWorkerMode = 'idle' | 'drain' | 'daemon';

/** Reason a worker run stopped. */
export type LlmWorkerStopReason = 'empty' | 'stop' | 'max_wait_exceeded';

/** Final outcome status of a worker job. */
export type LlmWorkerJobStatus = 'done' | 'failed' | 'released';

/** Detailed reason a worker job finished or was released. */
export type LlmWorkerDoneReason =
    | 'completed'
    | 'error'
    | 'stopped'
    | 'aborted'
    | 'max_wait_exceeded'
    | 'cost_exceeds_limit';

/** Request options accepted per job in a generate worker (`signal` and `batch` are managed/disallowed). */
export type LlmWorkerCallOptions = Omit<LlmModelOptions, 'signal' | 'batch'>;

/** Job payload returned by `fetchJob` for a generate worker. */
export type LlmGenerateWorkerJob<J> = {
    job: J;
    input: LlmModelInput;
    options?: LlmWorkerCallOptions;
};

/** Job payload returned by `fetchJob` for an embed worker. */
export type LlmEmbedWorkerJob<J> = {
    job: J;
    input: LlmEmbedInput | readonly LlmEmbedInput[];
    task?: LlmEmbedTask;
    dimensions?: number;
};

/** Timing, retry, and completion metadata passed to `onJobDone`. */
export type LlmWorkerJobInfo = {
    status: LlmWorkerJobStatus;
    reason: LlmWorkerDoneReason;
    attempts: number;
    waitMs: number;
    attemptMs: number;
};

/** Attempt metadata passed to `onAttempt`. */
export type LlmWorkerAttemptInfo = {
    attempt: number;
    durationMs: number;
    willRetry: boolean;
    error?: LlmError;
};

/** Global backoff metadata passed to `onBackoff`. */
export type LlmWorkerBackoffInfo = {
    lockedUntil: number;
    waitMs: number;
    error: LlmError;
};

/** Callback or hook source where an uncaught error occurred. */
export type LlmWorkerErrorSource = 'fetchJob' | 'onAttempt' | 'onJobDone' | 'onIdle' | 'onHalt' | 'onBackoff';

/** Context describing an uncaught callback error reported to `onError`. */
export type LlmWorkerErrorContext<J = unknown> = {
    source: LlmWorkerErrorSource;
    job?: J;
};

/** Operational status snapshot of a pull worker. */
export type LlmWorkerStatus = {
    state: LlmWorkerState;
    mode: LlmWorkerMode;
    inFlight: number;
    finishing: number;
    buffered: number;
    lockedUntil: number;
    lastStoppedBy: LlmWorkerStopReason | 'error' | undefined;
    totals: { done: number; failed: number; released: number };
};

/** Aggregated counts and stop reason returned when a worker run finishes. */
export type LlmWorkerSummary = {
    done: number;
    failed: number;
    released: number;
    stoppedBy: LlmWorkerStopReason;
};

/** Common configuration shared by generate and embed pull workers. */
export type LlmWorkerCommonOptions<M extends string = never, J = unknown> = {
    /** Configured model name on bound `Llm` instance. */
    model: NoInfer<[M] extends [never] ? string : M>;
    /** Max concurrent in-flight jobs; capped by model/provider concurrency (default: cap or `5`). */
    concurrency?: number;
    /** Max buffered unstarted or retrying jobs (default: `effectiveConcurrency + 1`). */
    maxBufferSize?: number;
    /** Retry/wait overrides over `createLlm` `limiterOptions` (`undefined` keeps base). */
    limiterOptions?: LlmLimiterOptions;
    /**
     * **Per-attempt timeout in ms**: set `false` to disable.
     *
     * - triggers global backoff (`backoff_global`); fails job after `maxRetries + 1` own timeouts
     * - keep `(maxRetries + 1) × timeoutMs` well below `maxWaitMs`, else run halts with `max_wait_exceeded` and releases job
     */
    timeoutMs?: number | false;
    /** Called and awaited after every HTTP attempt (before `onJobDone` on final attempt). */
    onAttempt?: (job: J, info: LlmWorkerAttemptInfo) => unknown;
    /** Daemon only: called and awaited when queue drains before sleeping. */
    onIdle?: () => unknown;
    /**
     * **Halt hook**: called and awaited on `FETCH_FAILED`, `BUCKET_FAILED`, or `max_wait_exceeded` (never on `stop()`).
     *
     * - restarting from `onHalt` is permitted; add backoff to avoid tight restart loops
     * - pass `{ force: true }` to clear a persisted `max_wait_exceeded` lock
     */
    onHalt?: (error: LimiterError) => unknown;
    /** Called and awaited when attempt triggers new global backoff lock (`waitMs > 0`). */
    onBackoff?: (info: LlmWorkerBackoffInfo) => unknown;
    /** Receives uncaught errors from `fetchJob` and worker hooks. */
    onError?: (error: unknown, context: LlmWorkerErrorContext<J>) => void;
};

/** Configuration for generate pull worker (`kind?: 'generate'`). */
export type LlmGenerateWorkerOptions<M extends string = never, J = unknown> = LlmWorkerCommonOptions<M, J> & {
    /** Worker kind (`'generate'` by default). */
    kind?: 'generate';
    /** Worker-level request defaults (over model defaults, under per-job `options`). */
    defaults?: LlmDefaults;
    /** Worker-level `extra` defaults (over model `extra`, under per-job `options.extra`). */
    extra?: Record<string, unknown>;
    /** Serialized job fetcher; return `null`/`undefined` when empty (rejections halt with `FETCH_FAILED`). */
    fetchJob: () => LlmGenerateWorkerJob<J> | null | undefined | Promise<LlmGenerateWorkerJob<J> | null | undefined>;
    /** Called and awaited on job finish, failure, or release; holds concurrency slot until settled. */
    onJobDone?: (job: J, result: Result<LlmOutput, LlmError>, info: LlmWorkerJobInfo) => unknown;
};

/** Configuration for embed pull worker (`kind: 'embed'`). */
export type LlmEmbedWorkerOptions<M extends string = never, J = unknown> = LlmWorkerCommonOptions<M, J> & {
    /** Worker kind (`'embed'` for embedding models). */
    kind: 'embed';
    /** Serialized job fetcher; return `null`/`undefined` when empty (rejections halt with `FETCH_FAILED`). */
    fetchJob: () => LlmEmbedWorkerJob<J> | null | undefined | Promise<LlmEmbedWorkerJob<J> | null | undefined>;
    /** Called and awaited on job finish, failure, or release; holds concurrency slot until settled. */
    onJobDone?: (job: J, result: Result<LlmEmbedOutput, LlmError>, info: LlmWorkerJobInfo) => unknown;
};

/** Configuration for `createLlmWorker`. */
export type LlmWorkerOptions<M extends string = never, J = unknown> =
    | LlmGenerateWorkerOptions<M, J>
    | LlmEmbedWorkerOptions<M, J>;

/** Pull-based worker bound to configured model on `Llm` instance. */
export type LlmWorker = {
    /** One-shot run: processes jobs until `fetchJob()` returns `null`/`undefined` or run halts/stops. */
    drain(options?: { force?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>>;
    /** Daemon run: stays alive across empty periods, idling until `wake()` or `stop()`. */
    start(options?: { force?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>>;
    /** Wakes idle/draining daemon (or active `drain()`) to poll `fetchJob()` again. */
    wake(): LlmWorkerStatus;
    /**
     * **Stops active run**: returns active run summary promise.
     *
     * - pass `{ abort: true }` to abort in-flight HTTP calls
     * - never `await worker.stop()` inside worker callbacks; use `void worker.stop()`
     */
    stop(options?: { abort?: boolean }): Promise<Result<LlmWorkerSummary, LimiterError>>;
    /** Resolves when worker is idle (not running or sleeping in daemon mode). */
    whenIdle(): Promise<void>;
    /** True when worker is idle or sleeping in daemon mode. */
    isIdle(): boolean;
    /** Snapshot of worker state, counts, backoff lock, and current/last run totals. */
    getStatus(): LlmWorkerStatus;
};
