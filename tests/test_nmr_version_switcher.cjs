const assert = require("node:assert/strict")
const fs = require("node:fs")
const path = require("node:path")
const test = require("node:test")
const vm = require("node:vm")

const source = fs.readFileSync(
  path.join(__dirname, "../docs/_static/js/nmr-version-switcher.js"),
  "utf8",
)
const root = "https://docs.example/projects/nmr/"

class Option {
  constructor(text, value, defaultSelected = false, selected = false) {
    Object.assign(this, { text, value, defaultSelected, selected, disabled: false, title: "" })
  }
}

function makeHarness({ current, active, currentLabel = "dev", stableSlug = "stable", projectSlug = "spectrochempy-nmr", page = "userguide/reading.html", exists = () => true, preloaded = false, refreshedData = null }) {
  let listener
  let assigned
  const refreshRequests = []
  const select = {
    options: [],
    disabled: true,
    value: "",
    replaceChildren() {
      this.options = []
    },
    add(option) {
      this.options.push(option)
      if (option.selected) this.value = option.value
    },
  }
  const container = {
    dataset: {
      rtdProjectSlug: projectSlug,
      stableFallbackSlug: stableSlug,
      stableFallbackUrl: `${root}${stableSlug}/`,
      latestFallbackUrl: `${root}latest/`,
      currentVersionLabel: currentLabel,
    },
    querySelector() {
      return select
    },
  }
  const document = {
    addEventListener(_name, callback) {
      listener = callback
    },
    querySelectorAll() {
      return [container]
    },
    documentElement: { classList: { add() {} } },
  }
  const window = {
    location: {
      href: `${root}${current.slug}/${page}`,
      pathname: `${root}${current.slug}/${page}`,
      search: "?source=selector",
      hash: "#section",
      assign(url) {
        assigned = url
      },
    },
    ReadTheDocsEventData: preloaded
      ? { data: () => ({ versions: { current, active } }) }
      : undefined,
  }
  const fetch = async (url, options) => {
    if (new URL(url).pathname === "/_/addons/") {
      refreshRequests.push({url: String(url), options})
      return {ok: Boolean(refreshedData), json: async () => refreshedData}
    }
    const ok = exists(String(url))
    return { ok, status: ok ? 200 : 404 }
  }
  vm.runInNewContext(source, { document, window, URL, Option, fetch, Map, String, Array })
  if (!preloaded) {
    listener({ detail: { data: () => ({ versions: { current, active } }) } })
  }
  return { select, refreshRequests, get assigned() { return assigned } }
}

const latest = {
  slug: "latest",
  type: "branch",
  built: true,
  urls: { documentation: `${root}latest/` },
}
const stable = {
  slug: "stable",
  type: "branch",
  built: true,
  urls: { documentation: `${root}stable/` },
}
const currentReleaseTag = {
  slug: "spectrochempy-nmr-v0.7.0",
  type: "tag",
  built: true,
  urls: { documentation: `${root}spectrochempy-nmr-v0.7.0/` },
}
const oldReleaseTag = {
  slug: "spectrochempy-nmr-v0.6.0",
  type: "tag",
  built: true,
  urls: { documentation: `${root}spectrochempy-nmr-v0.6.0/` },
}
const semverBranch = {
  slug: "0.8.0",
  type: "branch",
  built: true,
  urls: { documentation: `${root}0.8.0/` },
}

test("uses the managed stable branch rather than a possibly stale active tag", async () => {
  const page = makeHarness({
    current: latest,
    active: [latest, stable, currentReleaseTag, oldReleaseTag],
    preloaded: true,
  })
  assert.equal(page.select.value, "latest")
  assert.deepEqual(page.select.options.map((option) => option.text), ["stable", "latest dev"])
  assert.equal(page.select.options[0].disabled, false)

  page.select.value = "stable"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}stable/userguide/reading.html?source=selector#section`)
})

test("shows the stable branch's own compact release label", () => {
  const page = makeHarness({
    current: stable,
    active: [latest, stable, currentReleaseTag, oldReleaseTag],
    currentLabel: "0.7.0",
  })
  assert.equal(page.select.value, "stable")
  assert.deepEqual(page.select.options.map((option) => option.text), ["0.7.0", "latest dev"])
})

test("switches between latest and a separately named stable preview", async () => {
  const preview = {
    ...stable,
    slug: "stable-preview",
    urls: { documentation: `${root}stable-preview/` },
  }
  const page = makeHarness({
    current: latest,
    active: [latest, stable, preview],
    stableSlug: "stable-preview",
  })
  assert.equal(page.select.options[0].disabled, false)
  assert.equal(page.refreshRequests.length, 1)
  page.select.value = "stable"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}stable-preview/userguide/reading.html?source=selector#section`)

  const releasePage = makeHarness({
    current: preview,
    active: [latest, stable, preview],
    stableSlug: "stable-preview",
    currentLabel: "0.7.0",
  })
  assert.equal(releasePage.select.value, "stable")
  assert.equal(releasePage.select.options[0].text, "0.7.0")
  releasePage.select.value = "latest"
  releasePage.select.onchange()
  await new Promise(setImmediate)
  assert.equal(releasePage.assigned, `${root}latest/userguide/reading.html?source=selector#section`)
})

test("refreshes the standalone project's own version data", () => {
  const page = makeHarness({
    current: latest,
    active: [latest],
    stableSlug: "stable-preview",
    projectSlug: "spectrochempy-nmr-standalone",
  })
  assert.equal(page.refreshRequests.length, 1)
  assert.equal(new URL(page.refreshRequests[0].url).searchParams.get("project-slug"), "spectrochempy-nmr-standalone")
})

test("switches from stable to latest while preserving the internal page", async () => {
  const page = makeHarness({
    current: stable,
    active: [latest, stable, currentReleaseTag],
    currentLabel: "0.7.0",
  })
  page.select.value = "latest"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(
    page.assigned,
    `${root}latest/userguide/reading.html?source=selector#section`,
  )
})

test("does not mark an older tag page as the managed stable version", () => {
  const page = makeHarness({
    current: oldReleaseTag,
    active: [latest, stable, oldReleaseTag],
    currentLabel: "0.6.0",
  })
  assert.equal(page.select.value, "current")
  assert.equal(page.select.options[0].text, "0.6.0")
  assert.equal(page.select.options[0].disabled, true)
  assert.equal(page.select.options[1].text, "stable")
})

test("falls back to the stable home when the latest-only page is missing", async () => {
  const page = makeHarness({
    current: latest,
    active: [latest, stable, currentReleaseTag],
    page: "userguide/topspin_analysis.html",
    exists: (url) => !url.endsWith("topspin_analysis.html"),
  })
  page.select.value = "stable"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}stable/`)
})

test("falls back to the latest home when a stable-only page is missing", async () => {
  const page = makeHarness({
    current: stable,
    active: [latest, stable, currentReleaseTag],
    currentLabel: "0.7.0",
    page: "userguide/release_only.html",
    exists: (url) => !url.endsWith("release_only.html"),
  })
  page.select.value = "latest"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}latest/`)
})

test("uses the final release tag until the managed branch is available", () => {
  const page = makeHarness({ current: latest, active: [latest, currentReleaseTag] })
  assert.equal(page.select.options[0].text, "stable")
  assert.equal(page.select.options[0].disabled, false)
})

test("does not treat a SemVer-named branch as a stable release tag", async () => {
  const page = makeHarness({ current: latest, active: [latest, semverBranch, oldReleaseTag] })
  page.select.value = "stable"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(
    page.assigned,
    `${root}spectrochempy-nmr-v0.6.0/userguide/reading.html?source=selector#section`,
  )
})

test("disables stable instead of offering a missing release route", () => {
  const page = makeHarness({ current: latest, active: [latest] })
  assert.equal(page.select.options[0].text, "stable")
  assert.equal(page.select.options[0].disabled, true)
})

test("recovers stable from a stale Addons response with a page-scoped refresh", async () => {
  const page = makeHarness({
    current: latest,
    active: [latest],
    refreshedData: {versions: {current: latest, active: [latest, stable]}},
  })
  assert.equal(page.select.options[0].disabled, true)
  await new Promise(setImmediate)
  assert.equal(page.select.options[0].disabled, false)
  assert.equal(page.refreshRequests.length, 1)
  const request = page.refreshRequests[0]
  const url = new URL(request.url)
  assert.equal(url.origin, "https://docs.example")
  assert.equal(url.searchParams.get("project-slug"), "spectrochempy-nmr")
  assert.equal(url.searchParams.get("version-slug"), "latest")
  assert.equal(url.searchParams.get("url"), `${root}latest/userguide/reading.html`)
  assert(url.searchParams.has("_nmr_refresh"))
  assert.equal(request.options.cache, "no-store")
})

test("refreshes once to discover a newly activated candidate even when stable is cached", async () => {
  const page = makeHarness({current: latest, active: [latest, stable]})
  await new Promise(setImmediate)
  assert.equal(page.refreshRequests.length, 1)
})

const prerelease = {
  slug: "prerelease", type: "branch", active: true, built: true, hidden: false,
  urls: {documentation: `${root}prerelease/`},
}

test("exposes a built candidate only as an explicit third choice", async () => {
  const page = makeHarness({current: latest, active: [latest, stable, prerelease]})
  assert.equal(page.select.value, "latest")
  assert.deepEqual(page.select.options.map(o => o.text), ["stable", "latest dev", "prerelease"])
  assert.equal(page.refreshRequests.length, 0)
  assert.equal(page.assigned, undefined)
  page.select.value = "prerelease"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}prerelease/userguide/reading.html?source=selector#section`)
})

test("shows the candidate version and falls back when an RC page is missing", async () => {
  const page = makeHarness({current: prerelease, active: [latest, stable, prerelease], currentLabel: "0.8.0rc1", exists: () => false})
  assert.equal(page.select.value, "prerelease")
  assert.equal(page.select.options[2].text, "0.8.0rc1")
  page.select.value = "stable"
  page.select.onchange()
  await new Promise(setImmediate)
  assert.equal(page.assigned, `${root}stable/`)
})

for (const state of [{built: false}, {hidden: true}, {active: false}, {type: "tag"}]) {
  test(`does not advertise an unavailable candidate ${JSON.stringify(state)}`, () => {
    const page = makeHarness({current: latest, active: [latest, stable, {...prerelease, ...state}]})
    assert.deepEqual(page.select.options.map(o => o.value), ["stable", "latest"])
  })
}

test("discovers an RC from a refreshed Addons response while stable is already cached", async () => {
  const page = makeHarness({current: latest, active: [latest, stable], refreshedData: {versions: {current: latest, active: [latest, stable, prerelease]}}})
  await new Promise(setImmediate)
  assert.deepEqual(page.select.options.map(o => o.value), ["stable", "latest", "prerelease"])
  assert.equal(page.refreshRequests.length, 1)
})
