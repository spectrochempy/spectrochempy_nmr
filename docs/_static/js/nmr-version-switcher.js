(() => {
  const RELEASE_TAG = /^(?:spectrochempy-nmr-v|v)?(\d+)\.(\d+)\.(\d+)$/;

  function documentationRoot(version) {
    try {
      const url = new URL(version?.urls?.documentation);
      if (!['https:', 'http:'].includes(url.protocol)) return null;
      url.search = '';
      url.hash = '';
      if (!url.pathname.endsWith('/')) url.pathname += '/';
      return url;
    } catch {
      return null;
    }
  }

  function releaseVersion(version) {
    const match = [version?.slug, version?.ref]
      .map((value) => String(value || '').match(RELEASE_TAG))
      .find(Boolean);
    if (!match) return null;
    return {
      text: `${match[1]}.${match[2]}.${match[3]}`,
      tuple: match.slice(1).map(Number),
    };
  }

  function compareReleaseVersions(left, right) {
    const a = releaseVersion(left)?.tuple || [0, 0, 0];
    const b = releaseVersion(right)?.tuple || [0, 0, 0];
    for (let index = 0; index < a.length; index += 1) {
      if (a[index] !== b[index]) return b[index] - a[index];
    }
    return 0;
  }

  function sameVersion(left, right) {
    if (!left || !right) return false;
    if (left.slug && right.slug && left.slug === right.slug) return true;
    const leftUrl = documentationRoot(left);
    const rightUrl = documentationRoot(right);
    return Boolean(leftUrl && rightUrl && leftUrl.href === rightUrl.href);
  }

  function stableVersion(versions, container) {
    const active = versions.active.filter(
      (version) => version.active !== false && version.built && !version.hidden && documentationRoot(version),
    );
    const releases = active
      .filter(
        (version) =>
          version.type === 'tag' &&
          version.slug !== 'stable' &&
          version.slug !== 'latest' &&
          releaseVersion(version),
      )
      .sort(compareReleaseVersions);
    const stableBranch = active.find(
      (version) => version.slug === container.dataset.stableFallbackSlug && version.type === 'branch',
    );
    if (stableBranch) {
      return {...stableBranch, available: true};
    }
    if (releases.length) return {...releases[0], available: true};

    return {
      slug: container.dataset.stableFallbackSlug,
      type: 'tag',
      available: false,
      urls: {documentation: container.dataset.stableFallbackUrl},
    };
  }

  function latestVersion(versions, container) {
    return versions.active.find(
      (version) => version.slug === 'latest' && version.built && !version.hidden && documentationRoot(version),
    ) || {
      slug: 'latest',
      type: 'branch',
      built: true,
      urls: {documentation: container.dataset.latestFallbackUrl},
    };
  }

  function prereleaseVersion(versions) {
    return versions.active.find((version) =>
      version.slug === 'prerelease' && version.type === 'branch' &&
      version.active !== false && version.built && !version.hidden && documentationRoot(version),
    );
  }

  function currentVersionLabel(current, stable, latest, container) {
    if (current.slug === 'prerelease') return container.dataset.currentVersionLabel || 'prerelease';
    if (sameVersion(current, stable)) {
      return container.dataset.currentVersionLabel || 'stable';
    }
    if (sameVersion(current, latest) || current.slug === 'latest') {
      const buildLabel = container.dataset.currentVersionLabel || 'dev';
      return buildLabel === 'dev' ? 'latest dev' : buildLabel;
    }
    if (current.type === 'external') return `PR #${current.slug}`;
    const release = releaseVersion(current);
    if (release) return release.text;
    return current.display_name || current.verbose_name || current.slug || 'NMR';
  }

  function relativePagePath(current) {
    const currentRoot = documentationRoot(current);
    const pathname = window.location.pathname;
    if (currentRoot && pathname.startsWith(currentRoot.pathname)) {
      return pathname.slice(currentRoot.pathname.length).replace(/^\/+/, '');
    }

    // RTD PR previews use a build-specific version segment in this route.
    const marker = '/projects/nmr/';
    const markerIndex = pathname.indexOf(marker);
    if (markerIndex >= 0) {
      const afterProject = pathname.slice(markerIndex + marker.length);
      const nextSlash = afterProject.indexOf('/');
      return nextSlash < 0 ? '' : afterProject.slice(nextSlash + 1);
    }
    return pathname.replace(/^\/+/, '');
  }

  async function pageExists(url) {
    try {
      let response = await fetch(url, {method: 'HEAD', cache: 'no-store', redirect: 'follow'});
      if (response.status === 405 || response.status === 501) {
        response = await fetch(url, {method: 'GET', cache: 'no-store', redirect: 'follow'});
      }
      return response.ok;
    } catch {
      return false;
    }
  }

  async function navigateToVersion(target, current) {
    const root = documentationRoot(target);
    if (!root) return;

    const relativePath = relativePagePath(current);
    const candidate = new URL(relativePath || 'index.html', root);
    if (await pageExists(candidate)) {
      candidate.search = window.location.search;
      candidate.hash = window.location.hash;
      window.location.assign(candidate.href);
      return;
    }

    window.location.assign(root.href);
  }

  function populate(data) {
    const versions = data?.versions;
    if (!versions?.current || !Array.isArray(versions.active)) return;

    document.querySelectorAll('.nmr-version-switcher').forEach((container) => {
      const select = container.querySelector('select');
      if (!select) return;

      const current = versions.current;
      const stable = stableVersion(versions, container);
      const latest = latestVersion(versions, container);
      const prerelease = prereleaseVersion(versions);
      const currentIsStable = sameVersion(current, stable);
      const currentIsLatest = sameVersion(current, latest) || current.slug === 'latest';
      const currentIsPrerelease = prerelease && sameVersion(current, prerelease);
      const currentKey = currentIsStable ? 'stable' : currentIsLatest ? 'latest' : currentIsPrerelease ? 'prerelease' : 'current';
      const currentLabel = currentVersionLabel(current, stable, latest, container);
      const targets = new Map([
        ['stable', stable],
        ['latest', latest],
      ]);
      if (prerelease) targets.set('prerelease', prerelease);

      select.replaceChildren();
      if (currentKey === 'current') {
        const currentOption = new Option(currentLabel, 'current', true, true);
        currentOption.disabled = true;
        select.add(currentOption);
      }
      const options = [
        ['stable', currentKey === 'stable' ? currentLabel : 'stable'],
        ['latest', currentKey === 'latest' ? currentLabel : 'latest dev'],
      ];
      if (prerelease) options.push(['prerelease', currentKey === 'prerelease' ? currentLabel : 'prerelease']);
      for (const [key, label] of options) {
        const option = new Option(label, key, currentKey === key, currentKey === key);
        option.title =
          key === 'stable'
            ? 'Stable documentation'
            : key === 'prerelease' ? 'Opt-in release-candidate documentation' : 'Latest development documentation';
        option.disabled = key === 'stable' && !stable.available;
        select.add(option);
      }

      select.title = `NMR documentation version: ${currentLabel}`;
      select.disabled = false;
      select.onchange = () => {
        const target = targets.get(select.value);
        if (target) void navigateToVersion(target, current);
      };
      document.documentElement.classList.add('nmr-version-switcher-ready');
    });
  }

  let refreshRequested = false;

  async function refreshMissingStable(data) {
    const versions = data?.versions;
    if (refreshRequested || !versions?.current || !Array.isArray(versions.active)) return;
    const containers = Array.from(document.querySelectorAll('.nmr-version-switcher'));
    if (prereleaseVersion(versions) && containers.some((container) => versions.active.some((version) =>
      version.slug === container.dataset.stableFallbackSlug && version.built && !version.hidden,
    ))) return;
    refreshRequested = true;

    // The shared Addons response can remain cached after activating a version.
    // Request page-scoped data once instead of leaving stable disabled forever.
    try {
      const endpoint = new URL('/_/addons/', window.location.href);
      endpoint.searchParams.set('api-version', '1');
      endpoint.searchParams.set('project-slug', containers[0]?.dataset.rtdProjectSlug || 'spectrochempy-nmr');
      endpoint.searchParams.set('version-slug', versions.current.slug);
      endpoint.searchParams.set('url', window.location.href);
      endpoint.searchParams.set('_nmr_refresh', String(Date.now()));
      const response = await fetch(endpoint, {cache: 'no-store'});
      if (!response.ok) return;
      const fresh = await response.json();
      if (fresh?.versions?.current?.slug !== versions.current.slug) return;
      populate(fresh);
    } catch {
      // Keep the original menu usable if the optional refresh is unavailable.
    }
  }

  function handleAddonsData(data) {
    try {
      populate(data);
      void refreshMissingStable(data);
    } catch {
      // Leave the native Read the Docs flyout available if its data is invalid.
    }
  }

  // The Addons event may fire before deferred documentation scripts load.
  if (window.ReadTheDocsEventData !== undefined) {
    try {
      handleAddonsData(window.ReadTheDocsEventData.data());
    } catch {
      // Subscribe below and leave the native flyout available as a fallback.
    }
  }
  document.addEventListener('readthedocs-addons-data-ready', (event) => {
    handleAddonsData(event.detail.data());
  });
})();
