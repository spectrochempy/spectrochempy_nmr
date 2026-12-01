const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../docs/_static/js/nmr-search.js'), 'utf8');
const origin = 'https://nmr.spectrochempy.fr';

class Element {
  constructor(tag = 'div') {
    this.tag = tag;
    this.children = [];
    this.textContent = '';
  }
  set innerHTML(_value) { throw new Error('API content must not be interpreted as HTML'); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

function result(project = 'spectrochempy-nmr-standalone', version = 'latest') {
  return {
    project: {slug: project}, version: {slug: version},
    domain: project === 'spectrochempy' ? 'https://www.spectrochempy.fr' : origin,
    path: `/${version}/userguide/apodization.html`,
    title: 'Apodization', blocks: [{type: 'section', id: 'windows', content: 'Apply an apodization window.'}],
  };
}

async function harness({search = '?q=apodization', version = 'latest', coreVersion = 'latest', data,
  status = 200, storage = new Map(), storageDisabled = false, missingForm = false} = {}) {
  const nodes = Object.fromEntries(['nmr-common-search', 'nmr-search-status', 'nmr-search-results',
    'nmr-search-pages', 'nmr-local-search'].map(id => [id, new Element()]));
  const fields = {q: {value: ''}, scope: {value: ''}};
  nodes['nmr-common-search'].querySelector = selector => fields[selector.includes('"q"') ? 'q' : 'scope'];
  nodes['nmr-common-search'].dataset = {
    nmrProject: 'spectrochempy-nmr-standalone', nmrVersion: version,
    nmrLabel: version === 'latest' ? 'latest' : '0.7.0', nmrRoot: `${origin}/`,
    coreVersion, coreRoot: `https://www.spectrochempy.fr/${coreVersion}/`,
  };
  nodes['nmr-local-search'].href = `${origin}/${version}/local-search.html`;
  const requests = [];
  vm.runInNewContext(source, {
    document: {
      getElementById: id => missingForm && id === 'nmr-common-search' ? null : nodes[id],
      createElement: tag => new Element(tag),
    },
    window: {
      location: {href: `${origin}/${version}/search.html${search}`, search},
      sessionStorage: {
        getItem: key => { if (storageDisabled) throw new Error('Disabled'); return storage.get(key); },
        setItem: (key, value) => { if (storageDisabled) throw new Error('Disabled'); storage.set(key, value); },
      },
    },
    URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
    fetch: async (url, options) => {
      requests.push({url: new URL(url), options});
      return {ok: status === 200, status, json: async () => data || {
        count: 2, next: null, results: [result(), result('spectrochempy')],
      }};
    },
  });
  await new Promise(setImmediate);
  return {nodes, fields, requests, storage, items: nodes['nmr-search-results'].children};
}

test('submits one same-origin request for both explicit latest versions', async () => {
  const h = await harness();
  assert.equal(h.requests.length, 1);
  assert.equal(h.requests[0].url.origin, origin);
  assert.equal(h.requests[0].url.pathname, '/_/api/v3/search/');
  assert.equal(h.requests[0].url.searchParams.get('q'),
    'project:spectrochempy-nmr-standalone/latest project:spectrochempy/latest apodization');
  assert.equal(h.requests[0].options.headers.Accept, 'application/json');
  assert.equal(h.items.length, 2);
  assert.equal(h.items[0].children[0].children[0].href,
    `${origin}/latest/userguide/apodization.html#windows`);
});

test('pairs the stable preview with core 1.4.0 and labels both versions', async () => {
  const h = await harness({version: 'stable-preview', coreVersion: '1.4.0', data: {
    count: 2, results: [result('spectrochempy-nmr-standalone', 'stable-preview'), result('spectrochempy', '1.4.0')],
  }});
  assert.match(h.requests[0].url.searchParams.get('q'), /project:spectrochempy\/1\.4\.0/);
  assert.equal(h.items[0].children[1].textContent, 'NMR 0.7.0');
  assert.equal(h.items[1].children[1].textContent, 'Core 1.4.0');
});

test('supports separate NMR and core scopes', async () => {
  for (const scope of ['nmr', 'core']) {
    const project = scope === 'nmr' ? 'spectrochempy-nmr-standalone' : 'spectrochempy';
    const h = await harness({search: `?q=window&scope=${scope}`, data: {count: 1, results: [result(project)]}});
    assert.equal(h.requests[0].url.searchParams.get('q'), `project:${project}/latest window`);
    assert.equal(h.fields.scope.value, scope);
    assert.equal(h.items.length, 1);
  }
});

test('uses cached results without another request, and tolerates disabled storage', async () => {
  const first = await harness();
  const second = await harness({storage: first.storage});
  assert.equal(second.requests.length, 0);
  assert.equal(second.items.length, 2);
  const disabled = await harness({storageDisabled: true});
  assert.equal(disabled.items.length, 2);
});

test('renders API titles and snippets as text', async () => {
  const item = result();
  item.title = '<img src=x onerror=alert(1)>';
  item.blocks[0].content = '<script>alert(1)</script>';
  const h = await harness({data: {count: 1, results: [item]}});
  assert.equal(h.items[0].children[0].children[0].textContent, item.title);
  assert.equal(h.items[0].children[2].textContent, item.blocks[0].content);
});

test('rejects foreign domains and wrong versions instead of misrouting a result', async () => {
  const foreign = {...result(), domain: 'https://foreign.example'};
  const h = await harness({data: {count: 3, results: [foreign, result('spectrochempy', 'stable'), result()]}});
  assert.equal(h.items.length, 1);
  assert.match(h.items[0].children[0].children[0].href, /^https:\/\/nmr\.spectrochempy\.fr\/latest\//);
});

test('keeps queries and scope in safe, locally constructed pagination links', async () => {
  const h = await harness({search: '?q=window&scope=core&page=2', data: {
    count: 100, next: 'https://foreign.example', results: [result('spectrochempy')],
  }});
  const links = h.nodes['nmr-search-pages'].children.map(a => new URL(a.href));
  assert.deepEqual(links.map(u => u.searchParams.get('page')), ['1', '3']);
  assert.ok(links.every(u => u.origin === origin && u.searchParams.get('scope') === 'core'));
});

test('offers query-preserving local search when RTD is unavailable or rate-limits', async () => {
  for (const status of [429, 503]) {
    const h = await harness({status, search: '?q=phase%20correction'});
    assert.match(h.nodes['nmr-search-status'].textContent, /temporarily unavailable/);
    assert.equal(h.items.length, 0);
    assert.equal(new URL(h.nodes['nmr-local-search'].href).searchParams.get('q'), 'phase correction');
  }
});

test('does not request empty searches or run on other documentation pages', async () => {
  assert.equal((await harness({search: ''})).requests.length, 0);
  assert.equal((await harness({missingForm: true})).requests.length, 0);
});
