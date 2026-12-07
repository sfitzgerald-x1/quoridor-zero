// Binary self-play shard format. Written by both shard workers, read by train.py.
//
// Why it exists
// -------------
// The JSONL format spent 73.4s of every training iteration turning decimal text
// back into the float32 values the writer already had in memory: a 2.62 GB
// replay window of JSON text holding 2.04 GB of float32. Every record here is
// fixed-size, so the file is a header plus a flat float32 array and loading is
// `np.fromfile` + reshape.
//
// Layout
// ------
//   bytes  0..7   magic "QZSHARD\0"
//   uint32 8      version (1 or 2)
//   uint32 12     headerBytes (64) -- so a future version can grow the header
//   uint32 16     recordCount
//   uint32 20     featureLen (810)
//   uint32 24     policyLen (209)
//   uint32 28     maskLen (209)
//   uint32 32     zLen (1)
//   uint32 36     recordFloats (1229 at v1, 1232 at v2)
//   uint32 40     dtypeCode (1 = float32, little-endian)
//   uint32 44     stateLen (0 at v1, 3 at v2)
//   bytes  48..63 reserved, zero
//   then recordCount * recordFloats float32, little-endian:
//        features | policyTarget | legalMask | z            per record (v1)
//        ... | ply | historyStartPly | windowLen            appended (v2)
//
// The reader validates every field AND that the file length is exactly
// headerBytes + recordCount * recordFloats * 4. A truncated shard must fail
// loudly; the failure mode this whole pipeline is written to avoid is training
// happily on garbage.
//
// The extension is `.bin`, deliberately distinct from `.jsonl`, so a stale
// JSONL shard can never be reinterpreted as binary (and vice versa).
//
// Version 2, and what it does NOT change
// --------------------------------------
// The record is still fixed width and still one homogeneous float32 run, so
// `np.fromfile` + reshape is still the whole of loading and the trainer's hot
// path is untouched. What v2 adds is three columns of state the features cannot
// carry -- the true ply, the ply the repetition window opened at, and how many
// distinct positions that window holds -- because a shard was a set of POSITIONS
// and re-running search over one needs a STATE. Reconstructing the missing half
// was measured and it fails: the re-search re-entered its own root in-horizon on
// 7.573% of records against a pre-registered 2% ceiling.
//
// The window itself is variable length -- it is bounded only by plies since the
// last wall -- so it cannot live in a fixed record. It goes in a SIDECAR beside
// the shard, `<shard>.repwin`, with an offsets index; see `writeRepWindow`.
//
// A second sidecar, `<shard>.auxtgt`, carries the WALL-PHASE-PLAN section 4
// auxiliary targets, written only when QZ_AUX_TARGETS is on. It is per GAME
// rather than per record and it does NOT change the shard by one byte, which is
// what lets the knob be off-is-bit-identical; see `writeAuxTargets`.
//
// v1 shards keep loading everywhere, and the version is what dispatches. A
// v2-only field read against a v1 shard raises `ShardVersionError` NAMING the
// field -- never `undefined`, never a garbage float read at the wrong stride.
// The two are tied together so neither can be set without the other:
// `stateLen > 0` if and only if the version is 2.

import { writeFileSync, appendFileSync, renameSync, readFileSync } from 'node:fs';

export const SHARD_MAGIC = 'QZSHARD\0';
/** The version a writer emits when it has no state columns to write. */
export const SHARD_VERSION = 1;
/** The version a writer emits when it does. */
export const SHARD_VERSION_STATE = 2;
export const SHARD_HEADER_BYTES = 64;
export const SHARD_DTYPE_F32LE = 1;
export const SHARD_EXT = '.bin';
/** `ply | historyStartPly | windowLen`, in that order, after `z`. */
export const SHARD_STATE_FIELDS = 3;

/**
 * The repetition-window sidecar's extension.
 *
 * NOT `.bin`, and that is load-bearing rather than taste. `shard-*.bin` globs
 * and `endsWith('.bin')` filters decide the shard count in the orchestrator, in
 * `shardstat.mjs` and in the reanalyse suite; a sidecar those pick up is a shard
 * count that is silently double, or a "not a Quoridor Zero binary shard" throw from a
 * tool that was only counting files.
 */
export const REPWIN_EXT = '.repwin';
export const REPWIN_MAGIC = 'QZREPWIN';
export const REPWIN_VERSION = 1;
export const REPWIN_HEADER_BYTES = 32;
/** `(compactKey, count)` per entry, both uint32 LE. */
export const REPWIN_ENTRY_FIELDS = 2;
export const REPWIN_DTYPE_U32LE = 2;

/**
 * The auxiliary-target sidecar's extension. Not `.bin`, for `REPWIN_EXT`'s reason.
 *
 * PER GAME, not per record, and that is the whole design decision. Two of the
 * three targets -- the final distance margin and the final 128-slot wall map --
 * are properties of a game's TERMINAL position, so they take one value per game
 * and not one per record. Storing them per record would write 128 wall bits plus
 * a margin onto each of ~1700 rows to say the same 32 things: ~28x the bytes,
 * and 28x the surface for two rows of one game to disagree about what that game
 * ended in. The third target, plies-to-end, is genuinely per record -- and it is
 * a subtraction away from what the game entry already states, so it is not
 * stored either (see `AUX_ENTRY_FIELDS` for the expansion).
 */
export const AUXTGT_EXT = '.auxtgt';
export const AUXTGT_MAGIC = 'QZAUXTG\0';
export const AUXTGT_VERSION = 1;
export const AUXTGT_HEADER_BYTES = 32;
/**
 * One entry per GAME, eleven 4-byte slots, little-endian:
 *
 *   0 u32 gameIndex        the engine's own game index (`recordMeta` field 0)
 *   1 u32 startRecord      first record of this game, into the shard
 *   2 u32 count            how many records the game contributed
 *   3 u32 finalPly         absolute ply the game ended at (`pliesPlayed()`)
 *   4 i32 outcome          1 A win, -1 B win, 0 draw, 2 ongoing (ply-cap truncated)
 *   5 i32 finalMarginA     (B's distance to goal) - (A's distance), at the terminal
 *                          position, in plies. A-PERSPECTIVE and signed; see
 *                          `auxMarginFor` for the per-record mover flip.
 *   6 u32 firstMoverIsB    1 when the game's FIRST RECORD was B to move
 *   7-10 u32 wallMap[4]    128 bits, bit i = policy code (cells + i) is walled
 *
 * The per-record expansion, which is the trainer's whole job and needs no config:
 *
 *   pliesToEnd(i) = count - (i - startRecord)
 *   moverIsB(i)   = (firstMoverIsB + (i - startRecord)) % 2 === 1
 *   margin(i)     = moverIsB(i) ? -finalMarginA : finalMarginA
 *   wallMap(i)    = the game's wallMap
 *   auxWeight(i)  = outcome === AUX_OUTCOME_ONGOING ? 0 : 1
 *
 * numpy: `np.fromfile(path, dtype=np.int32, offset=32).reshape(-1, 11)` -- every
 * slot is 4 bytes and the two signed ones read correctly as int32, while the
 * unsigned ones are all small positives.
 */
export const AUX_ENTRY_FIELDS = 11;
export const AUX_WALL_MAP_WORDS = 4;
export const AUXTGT_DTYPE_I32LE = 3;
/** The outcome code for a ply-cap-truncated game: aux weight 0 on every record. */
export const AUX_OUTCOME_ONGOING = 2;

/** A v2-only field was read from a shard that does not have one. */
export class ShardVersionError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ShardVersionError';
  }
}

// Float32Array writes in host byte order. Every target here is little-endian,
// but assert it rather than silently emitting a file the reader will reject as
// NaN-filled garbage on some future big-endian host.
const HOST_IS_LE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

export function shardHeader({
  recordCount, featureLen, policyLen, maskLen = policyLen, zLen = 1, stateLen = 0
}) {
  const recordFloats = featureLen + policyLen + maskLen + zLen + stateLen;
  // The version is DERIVED from the data, never passed in. A header claiming v2
  // with no state columns, or v1 with them, would be a shard whose readers
  // disagree about its stride -- and there is no reason a caller would ever want
  // one, so there is no way to ask for one.
  const version = stateLen > 0 ? SHARD_VERSION_STATE : SHARD_VERSION;
  const header = Buffer.alloc(SHARD_HEADER_BYTES);
  header.write(SHARD_MAGIC, 0, 'latin1');
  header.writeUInt32LE(version, 8);
  header.writeUInt32LE(SHARD_HEADER_BYTES, 12);
  header.writeUInt32LE(recordCount, 16);
  header.writeUInt32LE(featureLen, 20);
  header.writeUInt32LE(policyLen, 24);
  header.writeUInt32LE(maskLen, 28);
  header.writeUInt32LE(zLen, 32);
  header.writeUInt32LE(recordFloats, 36);
  header.writeUInt32LE(SHARD_DTYPE_F32LE, 40);
  header.writeUInt32LE(stateLen, 44);
  return header;
}

/**
 * Write `count` records from a flat Float32Array laid out
 * [features | policyTarget | legalMask | z] per record.
 *
 * Writes to `${path}.tmp` and renames, so a reader (or the orchestrator's shard
 * count) never sees a partial shard -- the same atomicity the JSONL writers had.
 */
export function writeShard(path, records, count, {
  featureLen, policyLen, maskLen = policyLen, zLen = 1, stateLen = 0
}) {
  if (!HOST_IS_LE) {
    throw new Error('shard writer requires a little-endian host: the format is float32 LE');
  }
  const recordFloats = featureLen + policyLen + maskLen + zLen + stateLen;
  const needed = count * recordFloats;
  if (records.length < needed) {
    throw new Error(
      `shard buffer holds ${records.length} floats, need ${needed} for ${count} records`);
  }
  const body = Buffer.from(records.buffer, records.byteOffset, needed * 4);
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, shardHeader({
    recordCount: count, featureLen, policyLen, maskLen, zLen, stateLen
  }));
  appendFileSync(tmp, body);
  renameSync(tmp, path);
  return SHARD_HEADER_BYTES + needed * 4;
}

/**
 * Write one shard's repetition windows beside it.
 *
 * `windowLens[i]` entries belong to record `i`, and `entries` is their
 * concatenation as `(compactKey, count)` pairs -- exactly the shape the engine's
 * `recordWindow()` hands over. The offsets index is written out rather than left
 * to a consumer's prefix sum: it makes the file randomly addressable, and it
 * gives the reader a second statement of the same lengths to check the record's
 * `windowLen` column against. A shard and a sidecar that disagree is the failure
 * this pair exists to make loud.
 *
 * Same tmp+rename as the shard, for the same reason.
 */
export function writeRepWindow(path, windowLens, entries) {
  if (!HOST_IS_LE) {
    throw new Error('repetition-window writer requires a little-endian host: the format is uint32 LE');
  }
  const recordCount = windowLens.length;
  let entryCount = 0;
  const offsets = Buffer.alloc((recordCount + 1) * 4);
  for (let i = 0; i < recordCount; i += 1) {
    offsets.writeUInt32LE(entryCount, i * 4);
    const len = windowLens[i];
    if (!Number.isInteger(len) || len < 1) {
      throw new Error(`repetition window ${i}: length ${len} is not a positive integer`);
    }
    entryCount += len;
  }
  offsets.writeUInt32LE(entryCount, recordCount * 4);
  const needed = entryCount * REPWIN_ENTRY_FIELDS;
  if (entries.length !== needed) {
    throw new Error(
      `repetition window buffer holds ${entries.length} values, the lengths ` +
      `imply ${needed} for ${entryCount} entries across ${recordCount} records`);
  }

  const header = Buffer.alloc(REPWIN_HEADER_BYTES);
  header.write(REPWIN_MAGIC, 0, 'latin1');
  header.writeUInt32LE(REPWIN_VERSION, 8);
  header.writeUInt32LE(REPWIN_HEADER_BYTES, 12);
  header.writeUInt32LE(recordCount, 16);
  header.writeUInt32LE(entryCount, 20);
  header.writeUInt32LE(REPWIN_ENTRY_FIELDS, 24);
  header.writeUInt32LE(REPWIN_DTYPE_U32LE, 28);

  const tmp = `${path}.tmp`;
  writeFileSync(tmp, header);
  appendFileSync(tmp, offsets);
  appendFileSync(tmp, Buffer.from(entries.buffer, entries.byteOffset, needed * 4));
  renameSync(tmp, path);
  return REPWIN_HEADER_BYTES + offsets.length + needed * 4;
}

/**
 * Read a sidecar back as one array of `[key, count]` pairs per record.
 *
 * `expectedCount` is the shard's record count and is REQUIRED: a sidecar that
 * describes a different number of records than the shard it sits beside is the
 * one corruption that would otherwise read as a valid file, every record then
 * silently taking its neighbour's window.
 */
export function readRepWindow(path, expectedCount, label = path) {
  const buf = readFileSync(path);
  if (buf.length < REPWIN_HEADER_BYTES) {
    throw new Error(`${label}: only ${buf.length} bytes, shorter than the ${REPWIN_HEADER_BYTES}-byte header`);
  }
  if (buf.toString('latin1', 0, 8) !== REPWIN_MAGIC) {
    throw new Error(`${label}: bad magic (not a Quoridor Zero repetition-window sidecar)`);
  }
  const version = buf.readUInt32LE(8);
  if (version !== REPWIN_VERSION) {
    throw new Error(`${label}: sidecar version ${version}, expected ${REPWIN_VERSION}`);
  }
  const headerBytes = buf.readUInt32LE(12);
  if (headerBytes !== REPWIN_HEADER_BYTES) {
    throw new Error(`${label}: headerBytes ${headerBytes}, expected ${REPWIN_HEADER_BYTES}`);
  }
  const recordCount = buf.readUInt32LE(16);
  const entryCount = buf.readUInt32LE(20);
  const entryFields = buf.readUInt32LE(24);
  const dtypeCode = buf.readUInt32LE(28);
  if (entryFields !== REPWIN_ENTRY_FIELDS) {
    throw new Error(`${label}: entryFields ${entryFields}, expected ${REPWIN_ENTRY_FIELDS}`);
  }
  if (dtypeCode !== REPWIN_DTYPE_U32LE) {
    throw new Error(`${label}: dtypeCode ${dtypeCode}, expected uint32 LE`);
  }
  if (recordCount !== expectedCount) {
    throw new Error(
      `${label}: sidecar describes ${recordCount} records, the shard has ${expectedCount}`);
  }
  const expect = REPWIN_HEADER_BYTES + (recordCount + 1) * 4 + entryCount * REPWIN_ENTRY_FIELDS * 4;
  if (buf.length !== expect) {
    throw new Error(
      `${label}: file is ${buf.length} bytes, header implies ${expect} ` +
      `(${recordCount} records, ${entryCount} entries) -- truncated or mis-shaped`);
  }

  const offsetsAt = REPWIN_HEADER_BYTES;
  const entriesAt = offsetsAt + (recordCount + 1) * 4;
  const windows = [];
  let previous = buf.readUInt32LE(offsetsAt);
  if (previous !== 0) throw new Error(`${label}: offsets[0] is ${previous}, expected 0`);
  for (let i = 0; i < recordCount; i += 1) {
    const next = buf.readUInt32LE(offsetsAt + (i + 1) * 4);
    if (next < previous || next > entryCount) {
      throw new Error(`${label}: offsets[${i + 1}] is ${next}, not between ${previous} and ${entryCount}`);
    }
    const window = [];
    for (let k = previous; k < next; k += 1) {
      const at = entriesAt + k * REPWIN_ENTRY_FIELDS * 4;
      window.push([buf.readUInt32LE(at), buf.readUInt32LE(at + 4)]);
    }
    windows.push(window);
    previous = next;
  }
  if (previous !== entryCount) {
    throw new Error(`${label}: offsets end at ${previous}, expected ${entryCount}`);
  }
  return windows;
}

/** The sidecar path for a shard path: `shard-0000.bin` -> `shard-0000.bin.repwin`. */
export function repWindowPath(shardPath) {
  return `${shardPath}${REPWIN_EXT}`;
}

/**
 * Parse and validate a header out of a Buffer holding at least the first
 * SHARD_HEADER_BYTES of a shard. `totalBytes`, when given, is checked against
 * the record count -- that check is what catches a truncated file.
 */
export function readShardHeader(buf, totalBytes = null, label = 'shard') {
  if (buf.length < SHARD_HEADER_BYTES) {
    throw new Error(`${label}: only ${buf.length} bytes, shorter than the ${SHARD_HEADER_BYTES}-byte header`);
  }
  if (buf.toString('latin1', 0, 8) !== SHARD_MAGIC) {
    throw new Error(`${label}: bad magic (not a Quoridor Zero binary shard)`);
  }
  const version = buf.readUInt32LE(8);
  if (version !== SHARD_VERSION && version !== SHARD_VERSION_STATE) {
    throw new Error(
      `${label}: format version ${version}, expected ${SHARD_VERSION} or ${SHARD_VERSION_STATE}`);
  }
  const headerBytes = buf.readUInt32LE(12);
  if (headerBytes !== SHARD_HEADER_BYTES) {
    throw new Error(`${label}: headerBytes ${headerBytes}, expected ${SHARD_HEADER_BYTES}`);
  }
  const h = {
    version,
    headerBytes,
    recordCount: buf.readUInt32LE(16),
    featureLen: buf.readUInt32LE(20),
    policyLen: buf.readUInt32LE(24),
    maskLen: buf.readUInt32LE(28),
    zLen: buf.readUInt32LE(32),
    recordFloats: buf.readUInt32LE(36),
    dtypeCode: buf.readUInt32LE(40),
    // Byte 44 was reserved and therefore zero in every v1 shard ever written, so
    // reading it unconditionally gives v1 its own correct answer rather than a
    // special case.
    stateLen: buf.readUInt32LE(44)
  };
  if (h.dtypeCode !== SHARD_DTYPE_F32LE) throw new Error(`${label}: dtypeCode ${h.dtypeCode}, expected float32 LE`);
  // Version and state columns are one fact stated twice, and a disagreement
  // means the two readers of this file would use different strides. Refuse.
  if (version === SHARD_VERSION && h.stateLen !== 0) {
    throw new Error(
      `${label}: version ${SHARD_VERSION} with stateLen ${h.stateLen} -- a v1 shard carries no state columns`);
  }
  if (version === SHARD_VERSION_STATE && h.stateLen !== SHARD_STATE_FIELDS) {
    throw new Error(
      `${label}: version ${SHARD_VERSION_STATE} with stateLen ${h.stateLen}, expected ${SHARD_STATE_FIELDS} ` +
      '(ply | historyStartPly | windowLen)');
  }
  const summed = h.featureLen + h.policyLen + h.maskLen + h.zLen + h.stateLen;
  if (h.recordFloats !== summed) {
    throw new Error(`${label}: recordFloats ${h.recordFloats} disagrees with field sizes summing to ${summed}`);
  }
  if (totalBytes !== null) {
    const expect = SHARD_HEADER_BYTES + h.recordCount * h.recordFloats * 4;
    if (totalBytes !== expect) {
      throw new Error(
        `${label}: file is ${totalBytes} bytes, header implies ${expect} ` +
        `(${h.recordCount} records x ${h.recordFloats} floats) -- truncated or mis-shaped`);
    }
  }
  return h;
}

/**
 * Where the three v2 columns sit inside a record, or a NAMED refusal.
 *
 * This is the whole of version dispatch for a reader that wants the carried
 * state, and it exists so that wanting it from a v1 shard is impossible to do
 * quietly. The alternative -- indexing at `featureLen + 2 * policyLen + 1` and
 * hoping -- reads the first float of the NEXT record on a v1 shard: a finite,
 * plausible number, usually a feature plane value in [0, 1], which is exactly
 * the shape a ply column would have. Nothing downstream could tell.
 */
export function stateColumns(header, label = 'shard') {
  if (header.version !== SHARD_VERSION_STATE) {
    throw new ShardVersionError(
      `${label}: asked for the carried state (ply, historyStartPly, windowLen) of a ` +
      `version ${header.version} shard, which does not have one. Only shards written ` +
      `by an engine at record version ${SHARD_VERSION_STATE} carry it; a v1 corpus has ` +
      'to be reanalysed through the synthesis path, or regenerated.');
  }
  const base = header.featureLen + header.policyLen + header.maskLen + header.zLen;
  return { ply: base, historyStartPly: base + 1, windowLen: base + 2 };
}

/** The aux sidecar path for a shard path: `shard-0000.bin` -> `shard-0000.bin.auxtgt`. */
export function auxTargetsPath(shardPath) {
  return `${shardPath}${AUXTGT_EXT}`;
}

/** Per-record plies-to-end, expanded from a game entry. */
export function auxPliesToEnd(entry, recordIndex) {
  return entry.count - (recordIndex - entry.startRecord);
}

/**
 * Per-record margin, in the MOVER's frame -- the same frame `z` is in.
 *
 * THE SIGN. The value head is mover-perspective: `finish()` stamps `z = +1` when
 * the winner is that ply's mover and `-1` when it is not, so a record's targets
 * describe the position from the side to move. `finalMarginA` is stored in A's
 * frame because A-vs-B is the only frame that is the same for a whole game and
 * is legible in a hexdump; the flip to the mover's frame happens here.
 *
 * The two must agree in sign or the aux head teaches the trunk the opposite of
 * what the value head teaches it, on the same rows, with no error anywhere: at
 * the terminal position of a decisive game the winner stands on its goal row
 * (distance 0) and the loser does not (distance >= 1), so `sign(margin(i))` is
 * `z(i)` for every record of every won game. `computeAuxTargets` asserts exactly
 * that before writing, which is what makes a sign inversion a crash rather than
 * a slow, quiet, wrong-signed run.
 */
export function auxMarginFor(entry, recordIndex) {
  const moverIsB = (entry.firstMoverIsB + (recordIndex - entry.startRecord)) % 2 === 1;
  return moverIsB ? -entry.finalMarginA : entry.finalMarginA;
}

/** 0 for a ply-cap-truncated game, 1 otherwise. `z` cannot make this call. */
export function auxWeightOf(entry) {
  // A truncated game and a real draw both carry z = 0 on every record, so z is
  // not a discriminator here and `outcomes()` is. A truncated game has no final
  // position in the sense the targets mean -- it has a place the shard stopped
  // looking -- so its margin and wall map are recorded and then weighted out.
  return entry.outcome === AUX_OUTCOME_ONGOING ? 0 : 1;
}

/**
 * Write one shard's per-game auxiliary targets beside it.
 *
 * `entries` is one object per game, in shard order. Same tmp+rename as the
 * shard, for the same reason. The record count is written into the header so a
 * reader can refuse a sidecar that belongs to a different shard -- the
 * `readRepWindow` rule, and for a sharper reason here: a mismatched repetition
 * window makes a re-search wrong, while a mismatched aux sidecar makes every row
 * of the training window carry a neighbouring game's terminal position.
 */
export function writeAuxTargets(path, recordCount, entries) {
  if (!HOST_IS_LE) {
    throw new Error('aux-target writer requires a little-endian host: the format is int32 LE');
  }
  const header = Buffer.alloc(AUXTGT_HEADER_BYTES);
  header.write(AUXTGT_MAGIC, 0, 'latin1');
  header.writeUInt32LE(AUXTGT_VERSION, 8);
  header.writeUInt32LE(AUXTGT_HEADER_BYTES, 12);
  header.writeUInt32LE(recordCount, 16);
  header.writeUInt32LE(entries.length, 20);
  header.writeUInt32LE(AUX_ENTRY_FIELDS, 24);
  header.writeUInt32LE(AUXTGT_DTYPE_I32LE, 28);

  const body = Buffer.alloc(entries.length * AUX_ENTRY_FIELDS * 4);
  let covered = 0;
  for (let g = 0; g < entries.length; g += 1) {
    const e = entries[g];
    // The tiling is re-derived here rather than trusted, because this is the last
    // place the whole set is in one hand before it becomes a file. It catches gaps,
    // overlaps and a set that does not span the shard -- none of which is visible
    // from any single entry.
    //
    // What it does NOT catch, and this was measured rather than reasoned: the
    // constant-offset rival. Segmenting by (pliesPlayed - meanOpeningLength) instead
    // of by each game's own opening produces entries that are contiguous from zero
    // AND sum to the exact record total, so every check in this function passes them.
    // Only a cross-check against something OUTSIDE the entry set can reject it --
    // `computeAuxTargets` against the engine's per-record meta block at write time,
    // or `assertAuxMatchesShardPlies` against the shard's own ply column at read
    // time. Neither this function nor `readAuxTargets` can, and a reader that
    // believes otherwise is the reason this paragraph is here.
    if (e.startRecord !== covered) {
      throw new Error(
        `aux entry ${g} (game ${e.gameIndex}) starts at record ${e.startRecord}, ` +
        `the games before it cover ${covered} -- the entries do not tile the shard`);
    }
    if (!Number.isInteger(e.count) || e.count < 1) {
      throw new Error(`aux entry ${g} (game ${e.gameIndex}) has count ${e.count}, expected a positive integer`);
    }
    covered += e.count;
    if (e.wallMap.length !== AUX_WALL_MAP_WORDS) {
      throw new Error(`aux entry ${g}: wallMap has ${e.wallMap.length} words, expected ${AUX_WALL_MAP_WORDS}`);
    }
    const at = g * AUX_ENTRY_FIELDS * 4;
    body.writeUInt32LE(e.gameIndex, at);
    body.writeUInt32LE(e.startRecord, at + 4);
    body.writeUInt32LE(e.count, at + 8);
    body.writeUInt32LE(e.finalPly, at + 12);
    body.writeInt32LE(e.outcome, at + 16);
    body.writeInt32LE(e.finalMarginA, at + 20);
    body.writeUInt32LE(e.firstMoverIsB, at + 24);
    for (let w = 0; w < AUX_WALL_MAP_WORDS; w += 1) body.writeUInt32LE(e.wallMap[w], at + 28 + w * 4);
  }
  if (covered !== recordCount) {
    throw new Error(
      `aux entries cover ${covered} records, the shard has ${recordCount} -- ` +
      'refusing to write a sidecar that does not span its shard');
  }

  const tmp = `${path}.tmp`;
  writeFileSync(tmp, header);
  appendFileSync(tmp, body);
  renameSync(tmp, path);
  return AUXTGT_HEADER_BYTES + body.length;
}

/**
 * Read the aux sidecar back as one entry per game.
 *
 * `expectedCount` is the shard's record count and is REQUIRED, for
 * `readRepWindow`'s reason. Everything structural is re-checked here rather than
 * on the writer's word: a sidecar is read by a different process, on a different
 * node, weeks after it was written.
 */
export function readAuxTargets(path, expectedCount, label = path) {
  const buf = readFileSync(path);
  if (buf.length < AUXTGT_HEADER_BYTES) {
    throw new Error(`${label}: only ${buf.length} bytes, shorter than the ${AUXTGT_HEADER_BYTES}-byte header`);
  }
  if (buf.toString('latin1', 0, 8) !== AUXTGT_MAGIC) {
    throw new Error(`${label}: bad magic (not a Quoridor Zero aux-target sidecar)`);
  }
  const version = buf.readUInt32LE(8);
  if (version !== AUXTGT_VERSION) {
    throw new Error(`${label}: sidecar version ${version}, expected ${AUXTGT_VERSION}`);
  }
  const headerBytes = buf.readUInt32LE(12);
  if (headerBytes !== AUXTGT_HEADER_BYTES) {
    throw new Error(`${label}: headerBytes ${headerBytes}, expected ${AUXTGT_HEADER_BYTES}`);
  }
  const recordCount = buf.readUInt32LE(16);
  const gameCount = buf.readUInt32LE(20);
  const entryFields = buf.readUInt32LE(24);
  const dtypeCode = buf.readUInt32LE(28);
  if (entryFields !== AUX_ENTRY_FIELDS) {
    throw new Error(`${label}: entryFields ${entryFields}, expected ${AUX_ENTRY_FIELDS}`);
  }
  if (dtypeCode !== AUXTGT_DTYPE_I32LE) {
    throw new Error(`${label}: dtypeCode ${dtypeCode}, expected int32 LE`);
  }
  if (recordCount !== expectedCount) {
    throw new Error(
      `${label}: sidecar describes ${recordCount} records, the shard has ${expectedCount}`);
  }
  const expect = AUXTGT_HEADER_BYTES + gameCount * AUX_ENTRY_FIELDS * 4;
  if (buf.length !== expect) {
    throw new Error(
      `${label}: file is ${buf.length} bytes, header implies ${expect} ` +
      `(${gameCount} games x ${AUX_ENTRY_FIELDS} fields) -- truncated or mis-shaped`);
  }

  const entries = [];
  let covered = 0;
  for (let g = 0; g < gameCount; g += 1) {
    const at = AUXTGT_HEADER_BYTES + g * AUX_ENTRY_FIELDS * 4;
    const entry = {
      gameIndex: buf.readUInt32LE(at),
      startRecord: buf.readUInt32LE(at + 4),
      count: buf.readUInt32LE(at + 8),
      finalPly: buf.readUInt32LE(at + 12),
      outcome: buf.readInt32LE(at + 16),
      finalMarginA: buf.readInt32LE(at + 20),
      firstMoverIsB: buf.readUInt32LE(at + 24),
      wallMap: new Uint32Array(AUX_WALL_MAP_WORDS)
    };
    for (let w = 0; w < AUX_WALL_MAP_WORDS; w += 1) entry.wallMap[w] = buf.readUInt32LE(at + 28 + w * 4);
    // The read-side tiling check: gaps, overlaps, and a set that does not span the
    // shard. It is strictly weaker than it looks -- see `writeAuxTargets` -- because
    // a constant-offset segmentation is contiguous from zero and sums to the right
    // total. `assertAuxMatchesShardPlies` is the one that can reject that, and it
    // needs the shard, which this function deliberately does not read.
    if (entry.startRecord !== covered) {
      throw new Error(
        `${label}: game entry ${g} starts at record ${entry.startRecord}, the entries ` +
        `before it cover ${covered} -- the sidecar does not tile the shard`);
    }
    if (entry.count < 1) {
      throw new Error(`${label}: game entry ${g} has count ${entry.count}, expected at least 1`);
    }
    if (entry.firstMoverIsB !== 0 && entry.firstMoverIsB !== 1) {
      throw new Error(`${label}: game entry ${g} has firstMoverIsB ${entry.firstMoverIsB}, expected 0 or 1`);
    }
    if (entry.count > entry.finalPly) {
      throw new Error(
        `${label}: game entry ${g} claims ${entry.count} records but ended at ply ` +
        `${entry.finalPly} -- a game cannot record more plies than it played`);
    }
    covered += entry.count;
    entries.push(entry);
  }
  if (covered !== recordCount) {
    throw new Error(`${label}: game entries cover ${covered} records, the header says ${recordCount}`);
  }
  return entries;
}

/**
 * Prove the sidecar's segmentation against the SHARD, not against itself.
 *
 * This is the check that rejects the constant-offset rival, and the only one on the
 * read side that can. Every check inside `readAuxTargets` sees the entries alone,
 * and a segmentation built by subtracting the mean opening length from every game's
 * ply count is contiguous from zero and sums to the record total -- self-consistent,
 * and wrong on most games. Passing that sidecar to a trainer hands the majority of
 * rows a neighbouring game's terminal position.
 *
 * The shard is the outside witness. A v2 record carries its own absolute `ply`, so a
 * game entry claiming records [start, start + count) that ended at `finalPly` is
 * claiming those records run from `finalPly - count` to `finalPly - 1` -- and the
 * shard says what they actually are. Shifting a boundary breaks it immediately.
 *
 * v2 only, by construction: `stateColumns` refuses a v1 shard by name rather than
 * indexing into the next record and comparing plausible garbage.
 */
export function assertAuxMatchesShardPlies(entries, header, body, label = 'aux sidecar') {
  const { ply } = stateColumns(header, label);
  for (const entry of entries) {
    const first = body[entry.startRecord * header.recordFloats + ply];
    const last = body[(entry.startRecord + entry.count - 1) * header.recordFloats + ply];
    if (first !== entry.finalPly - entry.count) {
      throw new Error(
        `${label}: game ${entry.gameIndex} claims records ${entry.startRecord}..` +
        `${entry.startRecord + entry.count - 1} of a game that ended at ply ${entry.finalPly}, ` +
        `so its first record should be at ply ${entry.finalPly - entry.count}; the shard says ${first}`);
    }
    if (last !== entry.finalPly - 1) {
      throw new Error(
        `${label}: game ${entry.gameIndex}'s last record should be at ply ${entry.finalPly - 1}; ` +
        `the shard says ${last}`);
    }
  }
}
