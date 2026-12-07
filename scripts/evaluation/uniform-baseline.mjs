import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createLcg32 } from '../../js/lcg32.mjs';
import { legalActions } from '../../js/normal-duel-engine.mjs';

function digest(url) {
  return createHash('sha256').update(readFileSync(url)).digest('hex');
}

export function createEngineAdapter() {
  const id = 'seeded-uniform';
  const version = 'lcg32-uniform-v1';
  return Object.freeze({
    id, version,
    baselineTrustRoot: Object.freeze({
      baselineId: id,
      baselineVersion: version,
      adapterSha256: digest(new URL(import.meta.url)),
      rulesSha256: digest(new URL('../../js/normal-duel-engine.mjs', import.meta.url)),
      rngSha256: digest(new URL('../../js/lcg32.mjs', import.meta.url))
    }),
    capabilities: Object.freeze({ nodeBudget: true }),
    createSession({ seed }) {
      const random = createLcg32(seed);
      return {
        selectAction({ config, state }) {
          const actions = legalActions(config, state);
          if (actions.length === 0) throw new Error('terminal state');
          // Discard the short tail of the uint32 range to sample without modulo bias.
          const limit = 2 ** 32 - (2 ** 32 % actions.length);
          let sample;
          do { sample = random(); } while (sample >= limit);
          return { action: actions[sample % actions.length], stats: { nodes: 1, depth: 0 } };
        },
        observe() {},
        close() {}
      };
    }
  });
}
