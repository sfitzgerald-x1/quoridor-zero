import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, rm } from 'node:fs/promises';
import { dirname } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const release = 'quoridor-zero-v1';
const expected = '5045033cfc2c2526a5b256da3e756ce4457e8de90cbec0dd99b0b664e5a1f336';
const url = `https://huggingface.co/scottfitz/${release}/resolve/main/model.pt`;
const destination = fileURLToPath(new URL(`../weights/${release}/model.pt`, import.meta.url));

async function verify(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  const actual = hash.digest('hex');
  if (actual !== expected) throw new Error(`SHA-256 mismatch at ${path}: expected ${expected}, got ${actual}`);
}

async function fetchWeights() {
  try {
    await verify(destination);
    console.log(`Already verified ${destination}`);
    return;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  await mkdir(dirname(destination), { recursive: true });
  const temporary = `${destination}.${randomUUID()}.part`;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Download returned HTTP ${response.status}`);
    await pipeline(Readable.fromWeb(response.body), createWriteStream(temporary, { flags: 'wx' }));
    await verify(temporary);
    await rename(temporary, destination);
    console.log(`Verified ${destination}`);
  } finally {
    await rm(temporary, { force: true });
  }
}

await fetchWeights();
