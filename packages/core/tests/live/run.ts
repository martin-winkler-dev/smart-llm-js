// Copyright 2026 Martin Winkler
// SPDX-License-Identifier: Apache-2.0

import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';

// -------------------------------------------------------------------
// --- 1. Types
// -------------------------------------------------------------------

/** Suite config for one provider name. */
type LiveProvider = { files: string[]; timeoutMs: number; needs: string };

// -------------------------------------------------------------------
// --- 2. Constants
// -------------------------------------------------------------------

/** Repository root. */
const ROOT = resolve(import.meta.dir, '../../../..');

/** Per-test timeout for default suites. */
const TIMEOUT_MS = 300_000;

/** Providers accepted by `bun run test:live`; file paths relative to repo root. */
const PROVIDERS: Record<string, LiveProvider> = {
    deepseek: {
        files: ['packages/deepseek/tests/live/deepseek.live.ts'],
        timeoutMs: TIMEOUT_MS,
        needs: 'env DEEPSEEK_API_KEY',
    },
    gemini: {
        files: ['packages/gemini/tests/live/gemini.live.ts'],
        timeoutMs: TIMEOUT_MS,
        needs: 'env GEMINI_API_KEY',
    },
    'gemini-vertex': {
        files: ['packages/gemini/tests/live/gemini.live.ts'],
        timeoutMs: TIMEOUT_MS,
        needs: 'env GOOGLE_CLOUD_PROJECT, gcloud application-default credentials',
    },
    anthropic: {
        files: ['packages/anthropic/tests/live/anthropic.live.ts'],
        timeoutMs: TIMEOUT_MS,
        needs: 'env ANTHROPIC_API_KEY',
    },
    'anthropic-batch': {
        files: ['packages/anthropic/tests/live/batch.live.ts'],
        timeoutMs: 660_000,
        needs: 'env ANTHROPIC_API_KEY; opt-in, up to 11 min',
    },
    ollama: {
        files: ['packages/ollama/tests/live/ollama.live.ts'],
        timeoutMs: TIMEOUT_MS,
        needs: 'local Ollama server with bge-m3',
    },
};

// -------------------------------------------------------------------
// --- 3. Private Functions
// -------------------------------------------------------------------

/**
 * **Runs live suites for selected providers**: `bun packages/core/tests/live/run.ts <provider...>`.
 *
 * - missing or unknown provider: prints usage, exits 1, sends no requests
 * - sets `LIVE_PROVIDERS` (comma-separated); unselected suites skip
 * - runs `bun test` with selected files, highest timeout, and `--env-file .env` if present
 */
function main(): void {
    const names = process.argv.slice(2);
    const unknown = names.filter((name) => !Object.hasOwn(PROVIDERS, name));
    if (names.length === 0 || unknown.length > 0) {
        if (unknown.length > 0) {
            console.error(`Unknown provider: ${unknown.join(', ')}`);
        }
        printUsage();
        process.exit(1);
    }
    const selected = [...new Set(names)];
    const providers = selected.map((name) => PROVIDERS[name] as LiveProvider);
    const files = [...new Set(providers.flatMap((provider) => provider.files))].map((file) => `./${file}`);
    const timeoutMs = Math.max(...providers.map((provider) => provider.timeoutMs));
    const envFile = existsSync(join(ROOT, '.env')) ? ['--env-file', '.env'] : [];
    const child = Bun.spawnSync([process.execPath, 'test', '--timeout', String(timeoutMs), ...envFile, ...files], {
        cwd: ROOT,
        env: { ...process.env, LIVE_PROVIDERS: selected.join(',') },
        stdio: ['inherit', 'inherit', 'inherit'],
    });
    process.exit(child.exitCode ?? 1);
}

/** Prints CLI usage and provider requirements. */
function printUsage(): void {
    const width = Math.max(...Object.keys(PROVIDERS).map((name) => name.length));
    const lines = Object.entries(PROVIDERS).map(([name, provider]) => `  ${name.padEnd(width)}  ${provider.needs}`);
    console.error(`Usage: bun run test:live <provider...>\n\nProviders:\n${lines.join('\n')}`);
}

main();
