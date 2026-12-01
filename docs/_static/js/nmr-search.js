/* Shared search uses RTD's public, same-origin API. No account token is needed. */
(async () => {
  const form = document.getElementById('nmr-common-search');
  if (!form) return;
  const status = document.getElementById('nmr-search-status');
  const results = document.getElementById('nmr-search-results');
  const pages = document.getElementById('nmr-search-pages');
  const local = document.getElementById('nmr-local-search');
  const params = new URLSearchParams(window.location.search);
  const query = (params.get('q') || '').trim();
  const scope = ['all', 'nmr', 'core'].includes(params.get('scope'))
    ? params.get('scope') : 'all';
  const page = /^\d{1,5}$/.test(params.get('page') || '')
    ? Math.max(1, Number(params.get('page'))) : 1;
  const config = form.dataset;
  form.querySelector('[name="q"]').value = query;
  form.querySelector('[name="scope"]').value = scope;
  const localUrl = new URL(local.href, window.location.href);
  if (query) localUrl.searchParams.set('q', query);
  local.href = localUrl.href;
  if (!query) return;

  function node(tag, text) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function pageLink(label, number) {
    const url = new URL(window.location.href);
    url.search = new URLSearchParams({q: query, scope, page: String(number)});
    url.hash = '';
    const link = node('a', label);
    link.href = url.href;
    return link;
  }

  const projects = {};
  if (scope !== 'core') {
    projects[config.nmrProject] = {
      version: config.nmrVersion,
      root: new URL(`${encodeURIComponent(config.nmrVersion)}/`, config.nmrRoot),
      label: `NMR ${config.nmrLabel}`,
    };
  }
  if (scope !== 'nmr') {
    projects.spectrochempy = {
      version: config.coreVersion,
      root: new URL(config.coreRoot),
      label: `Core ${config.coreVersion}`,
    };
  }

  function resultLink(result) {
    const project = projects[result.project?.slug];
    if (!project || result.version?.slug !== project.version) return null;
    try {
      const url = new URL(result.path, result.domain);
      if (!['https:', 'http:'].includes(url.protocol)
          || url.origin !== project.root.origin
          || !url.pathname.startsWith(project.root.pathname)) return null;
      const block = result.blocks?.find((item) => item.type === 'section')
        || result.blocks?.[0];
      if (typeof block?.id === 'string') url.hash = block.id;
      return {url, project, block};
    } catch {
      return null;
    }
  }

  function render(data) {
    if (!Number.isFinite(data.count) || !Array.isArray(data.results)) {
      throw new Error('Invalid search response');
    }
    results.replaceChildren();
    pages.replaceChildren();
    for (const result of data.results) {
      const target = resultLink(result);
      if (!target) continue;
      const item = node('li');
      const heading = node('h2');
      const link = node('a', String(result.title || 'Documentation page'));
      link.href = target.url.href;
      heading.append(link);
      item.append(heading, node('p', target.project.label));
      if (typeof target.block?.content === 'string') {
        // API content is unescaped. Render text, never API-provided HTML.
        const content = target.block.content;
        const term = query.split(/\s+/)[0].toLowerCase();
        const start = Math.max(0, content.toLowerCase().indexOf(term) - 70);
        const excerpt = content.slice(start, start + 280);
        item.append(node('p', `${start ? '…' : ''}${excerpt}${start + 280 < content.length ? '…' : ''}`));
      }
      results.append(item);
    }
    if (data.results.length && !results.children.length) {
      throw new Error('Search returned unexpected projects or versions');
    }
    status.textContent = data.count ? `${data.count} matching pages.` : 'No matching pages.';
    if (page > 1) pages.append(pageLink('Previous results', page - 1));
    if (data.next) pages.append(pageLink('Next results', page + 1));
  }

  status.textContent = 'Searching…';
  const endpoint = new URL('/_/api/v3/search/', window.location.href);
  const filters = Object.entries(projects)
    .map(([slug, project]) => `project:${slug}/${project.version}`).join(' ');
  endpoint.search = new URLSearchParams({q: `${filters} ${query}`, page: String(page)});
  const cacheKey = `nmr-search-v1:${endpoint.href}`;
  try {
    try {
      const cached = JSON.parse(window.sessionStorage.getItem(cacheKey) || 'null');
      if (cached && Date.now() - cached.time < 300000) {
        render(cached.data);
        return;
      }
    } catch {
      // Storage may be disabled or stale. Search still works without it.
    }
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    let response;
    try {
      response = await fetch(endpoint.href, {
        signal: controller.signal,
        headers: {Accept: 'application/json'},
        cache: 'no-store',
      });
      if (!response.ok) throw new Error(`Search HTTP ${response.status}`);
      const data = await response.json();
      render(data);
      try {
        window.sessionStorage.setItem(cacheKey, JSON.stringify({time: Date.now(), data}));
      } catch {
        // A full or disabled cache must not hide search results.
      }
    } finally {
      clearTimeout(timeout);
    }
  } catch {
    results.replaceChildren();
    pages.replaceChildren();
    status.textContent = 'Search is temporarily unavailable. Try again in a minute or use local NMR search below.';
  }
})();
