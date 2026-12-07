import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const trainingDir = dirname(fileURLToPath(import.meta.url));
export const repoRoot = resolve(trainingDir, '..');
export const openingBook = resolve(process.env.QZ_BOOK_PATH || resolve(trainingDir, 'book4000.json'));
export const wasmRelease = resolve(repoRoot, 'rust/target/wasm-candidate/release');
