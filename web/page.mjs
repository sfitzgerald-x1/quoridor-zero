// How the build reads its options, and what it does with them to src/index.html. Apart from build.mjs so
// that it can be tested without building anything (../tests/web-page.test.mjs).

import { resultsAddresses } from './src/results.mjs';

// Every option, with its value when not given.
export const DEFAULTS = Object.freeze({ base: '/', canonical: '', 'site-name': '', 'back-href': '', 'back-text': '', 'body-end': '', results: '' });

const isAddress = (u) => { try { return ['http:', 'https:'].includes(new URL(u).protocol); } catch { return false; } };

// "--name value" pairs. Anything not understood stops the build: a mistyped option must not be a silent default.
export function readOptions(argv) {
  const options = { ...DEFAULTS };
  for (let i = 0; i < argv.length; i += 2) {
    const name = String(argv[i]).replace(/^--/, '');
    // hasOwn, not "in": the names every object inherits (constructor, toString) are not options
    if (!String(argv[i]).startsWith('--') || !Object.hasOwn(DEFAULTS, name)) throw new Error(`unknown option ${argv[i]} (the options are: ${Object.keys(DEFAULTS).map((k) => `--${k}`).join(', ')})`);
    if (argv[i + 1] === undefined) throw new Error(`${argv[i]} needs a value`);
    options[name] = String(argv[i + 1]);
  }
  if (!/^\/([A-Za-z0-9._~-]+\/)*$/.test(options.base) || options.base.split('/').some((seg) => seg === '.' || seg === '..')) throw new Error(`--base must begin and end with "/" and be plain path segments between, like /games/quoridor/ (got "${options.base}")`);
  for (const k of ['canonical', 'back-href']) if (options[k] && !isAddress(options[k])) throw new Error(`--${k} must be a whole http(s) address (got "${options[k]}")`);
  // The address of a board of results (the page reads {address}board and sends a finished game to {address}games).
  // It is published in the page, and the page adds to it, so: https (http only for this machine: localhost, 127.0.0.1, [::1]); no
  // name or password in it; no query, no fragment; ending in "/". The page keeps the same rule (src/results.mjs).
  if (options.results && !resultsAddresses(options.results)) throw new Error(`--results must be a plain https address ending in "/", like https://example.com/results/: no name or password in it, no query, no fragment (http is taken only for this machine: localhost, 127.0.0.1, [::1]) (got "${options.results}")`);
  if (!!options['back-href'] !== !!options['back-text']) throw new Error('--back-href and --back-text go together: a link needs both its address and its words');
  return options;
}

export const escapeHtml = (t) => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// The page's three places for what a host adds. Each is a line of the template, <!--build:NAME-->. A place
// that is not there exactly once stops the build; with nothing to add, its line is simply left out.
// The template is cut at the line and the text set between the two pieces. Nothing is "replaced", so no
// character in a value has a special meaning: a "$" stays a "$".
function fill(page, place, lines) {
  const pieces = page.split(`<!--build:${place}-->\n`);
  if (pieces.length !== 2) throw new Error(`src/index.html must have the line <!--build:${place}--> exactly once`);
  return pieces[0] + (lines.length ? lines.join('\n') + '\n' : '') + pieces[1];
}

// options: as readOptions returns them. bodyEnd: the text of the --body-end file ('' for none), which goes in
// as it is: it is the host's own HTML, trusted as the page's own code is, and nothing in it is escaped or checked.
export function fillPage(template, options, bodyEnd) {
  let page = fill(template, 'head', [
    ...(options.canonical ? [`<link rel="canonical" href="${escapeHtml(options.canonical)}" />`, `<meta property="og:url" content="${escapeHtml(options.canonical)}" />`] : []),
    ...(options['site-name'] ? [`<meta property="og:site_name" content="${escapeHtml(options['site-name'])}" />`] : []),
    ...(options.results ? [`<meta name="quoridor-zero:results" content="${escapeHtml(options.results)}" />`] : [])
  ]);
  page = fill(page, 'back', options['back-href'] ? ['<header class="bar">', `  <a class="back" href="${escapeHtml(options['back-href'])}">&larr; ${escapeHtml(options['back-text'])}</a>`, '</header>'] : []);
  return fill(page, 'body-end', bodyEnd ? [bodyEnd] : []);
}

// The headers file's template names the base path as {base}.
export const fillHeaders = (template, base) => template.split('{base}').join(base);
