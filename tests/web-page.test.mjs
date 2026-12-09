// The play page's build (web/): how it reads its options and what it puts into the page.
// No build is run here: web/page.mjs is plain functions over text.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { DEFAULTS, fillHeaders, fillPage, readOptions } from '../web/page.mjs';

const template = readFileSync(new URL('../web/src/index.html', import.meta.url), 'utf8');
const headers = readFileSync(new URL('../web/src/_headers', import.meta.url), 'utf8');

test('with no options the page adds nothing and names no other site', () => {
  const page = fillPage(template, readOptions([]), '');
  assert.ok(!page.includes('<!--build:'), 'no place for an option is left in the page');
  for (const absent of ['rel="canonical"', 'og:url', 'og:site_name', 'class="back"', '<header class="bar"', 'quoridor-zero:results']) assert.ok(!page.includes(absent), `${absent} is not in the page`);
  assert.deepEqual([...page.matchAll(/<script[^>]*>/g)].map((m) => m[0]), ['<script type="module" src="play.js">'], 'its one script is its own');
  // what the page links to outside its own folder: this repository and the published network, and nothing else
  const outside = [...page.matchAll(/(?:href|src)="(https?:[^"]*)"/g)].map((m) => new URL(m[1]).host);
  assert.deepEqual([...new Set(outside)].sort(), ['github.com', 'huggingface.co']);
});

test('each option lands in its place, once', () => {
  const options = readOptions(['--base', '/games/quoridor/', '--canonical', 'https://example.org/games/quoridor/', '--site-name', 'Example',
    '--back-href', 'https://example.org/', '--back-text', 'Back to the games']);
  const page = fillPage(template, options, '<script src="https://example.org/count.js"></script>');
  const once = (text) => assert.equal(page.split(text).length, 2, `${text} is in the page exactly once`);
  once('<link rel="canonical" href="https://example.org/games/quoridor/" />');
  once('<meta property="og:url" content="https://example.org/games/quoridor/" />');
  once('<meta property="og:site_name" content="Example" />');
  once('<a class="back" href="https://example.org/">&larr; Back to the games</a>');
  once('<script src="https://example.org/count.js"></script>\n</body>');
  assert.ok(page.indexOf('rel="canonical"') < page.indexOf('</head>') && page.indexOf('class="back"') < page.indexOf('<main>'));
});

test('a "$" in a value is a "$": nothing in a value is read as a pattern', () => {
  // each of these means something to String.replace when it is given a string to put in
  const tricky = "a $& b $' c $` d $$ e $1 f", shown = tricky.replaceAll('&', '&amp;');     // "&" is escaped where the page escapes
  const options = readOptions(['--canonical', "https://example.org/?q=$&$'$`$$", '--site-name', tricky, '--back-href', "https://example.org/$&/$'/$$/", '--back-text', tricky]);
  const page = fillPage(template, options, `<script>var s = "${tricky}";</script>`);
  const added = [
    `<link rel="canonical" href="https://example.org/?q=$&amp;$'$\`$$" />`,
    `<meta property="og:url" content="https://example.org/?q=$&amp;$'$\`$$" />`,
    `<meta property="og:site_name" content="${shown}" />`,
    '<header class="bar">',
    `  <a class="back" href="https://example.org/$&amp;/$'/$$/">&larr; ${shown}</a>`,
    '</header>',
    `<script>var s = "${tricky}";</script>`
  ];
  const lines = page.split('\n');
  for (const line of added) assert.equal(lines.filter((l) => l === line).length, 1, `this line is in the page exactly once: ${line}`);
  // and apart from those lines the page is exactly the plain page: nothing of it was pasted in a second time
  assert.equal(lines.filter((l) => !added.includes(l)).join('\n'), fillPage(template, readOptions([]), ''));
});

test('what is written into attributes and text is escaped; the end-of-body file is not', () => {
  const options = readOptions(['--site-name', 'A "quoted" <name> & more', '--back-href', 'https://example.org/?a=1&b=2', '--back-text', '<b>Back</b> & "on"']);
  const page = fillPage(template, options, '<p id="raw">as it is & <b>unescaped</b></p>');
  assert.ok(page.includes('content="A &quot;quoted&quot; &lt;name&gt; &amp; more"'));
  assert.ok(page.includes('href="https://example.org/?a=1&amp;b=2">&larr; &lt;b&gt;Back&lt;/b&gt; &amp; &quot;on&quot;</a>'));
  assert.ok(page.includes('<p id="raw">as it is & <b>unescaped</b></p>\n</body>'));
});

test('an option that is not one stops the build, and so does a value that cannot be used', () => {
  // names every object has are not options
  for (const name of ['--constructor', '--toString', '--hasOwnProperty', '--__proto__', '--valueOf']) assert.throws(() => readOptions([name, 'x']), /unknown option/, name);
  assert.throws(() => readOptions(['--bogus', 'x']), /unknown option/);
  assert.throws(() => readOptions(['base', '/x/']), /unknown option/);
  assert.throws(() => readOptions(['--base']), /needs a value/);
  for (const base of ['quoridor', '/quoridor', 'quoridor/', '/a/../b/', '/a/./b/', '//', '/a b/', '/a/$&/']) assert.throws(() => readOptions(['--base', base]), /--base must/, base);
  assert.throws(() => readOptions(['--canonical', 'not-an-address']), /whole http/);
  assert.throws(() => readOptions(['--back-href', 'javascript:alert(1)', '--back-text', 'x']), /whole http/);
  assert.throws(() => readOptions(['--back-href', 'https://example.org/']), /go together/);
  assert.throws(() => readOptions(['--back-text', 'Back']), /go together/);
  assert.deepEqual(readOptions([]), { ...DEFAULTS });
});

test('a board of results is asked for only where the build was told of one', () => {
  const page = fillPage(template, readOptions(['--results', 'https://example.org/results/']), '');
  assert.equal(page.split('<meta name="quoridor-zero:results" content="https://example.org/results/" />').length, 2);
  for (const bad of ['javascript:alert(1)', './results.json', '../elsewhere.json', '/etc/passwd', 'a b.json', '"><script>']) assert.throws(() => readOptions(['--results', bad]), /--results must/, bad);
});

test('the address of a board of results is published in the page, so it must be a plain one', () => {
  // a name or a password in it would be published; the page adds to it, so a query or a fragment would swallow what is added
  for (const bad of [
    'https://user:secret@example.org/results/', 'https://user@example.org/results/',
    'https://example.org/results/?key=1', 'https://example.org/results/?', 'https://example.org/results/#part', 'https://example.org/results/#',
    'https://example.org/results', 'https://example.org',                    // not ending in "/"
    'http://example.org/results/', 'http://192.168.1.5/results/', 'ftp://example.org/results/',   // not https, and not this machine
    ' https://example.org/results/', 'https://EXAMPLE.org/results/', 'https://example.org:443/results/', 'https:\\\\example.org\\results\\'   // not written as it will be used
  ]) assert.throws(() => readOptions(['--results', bad]), /--results must be a plain https address/, bad);
  for (const good of ['https://example.org/', 'https://example.org/results/', 'https://example.org:8443/a/b/', 'http://localhost:8787/', 'http://127.0.0.1:8787/results/', 'http://[::1]:8787/']) {
    assert.equal(readOptions(['--results', good]).results, good);
    assert.equal(fillPage(template, readOptions(['--results', good]), '').split(`<meta name="quoridor-zero:results" content="${good}" />`).length, 2, good);
  }
});

test('a template without one of its places stops the build', () => {
  for (const place of ['head', 'back', 'body-end']) {
    assert.throws(() => fillPage(template.replace(`<!--build:${place}-->\n`, () => ''), readOptions([]), ''), /exactly once/, place);
    assert.throws(() => fillPage(template.replace(`<!--build:${place}-->\n`, (line) => line + line), readOptions([]), ''), /exactly once/, place);
  }
});

test('the headers file is written for the base path', () => {
  assert.ok(fillHeaders(headers, '/').includes('\n/*\n') && fillHeaders(headers, '/').includes('\n/model/*\n'));
  const under = fillHeaders(headers, '/games/quoridor/');
  assert.ok(under.includes('\n/games/quoridor/*\n') && under.includes('\n/games/quoridor/ort/*\n') && !under.includes('{base}'));
});
