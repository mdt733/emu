import { parsePolicy } from './policy.js';
// Static-site bootstrap. No backend and no cross-origin policy fetches.
export function parseShowcaseManifest(value) {
  if (!value || value.schema !== 1 || value.mode !== 'showcase') {
    throw new Error('Invalid showcase manifest');
  }
  const policy = value.policy;
  if (typeof policy !== 'string' || !/^policies\/[a-zA-Z0-9_-]+\.emupolicy$/.test(policy)) {
    throw new Error('Showcase manifest must name a local policies/*.emupolicy file');
  }
  const source_url = typeof value.source_url === 'string' && /^https:\/\/github\.com\//.test(value.source_url)
    ? value.source_url : '';
  const source_commit = typeof value.source_commit === 'string' && /^[0-9a-f]{40}$/.test(value.source_commit)
    ? value.source_commit : '';
  return {
    policy, source_url, source_commit,
    trained: value.trained === true,
    autoplay: value.autoplay !== false,
    label: typeof value.label === 'string' ? value.label.slice(0, 100) : 'Published policy',
  };
}

export function showcasePolicyUrl(manifest, baseURI) {
  return new URL(manifest.policy, baseURI).href;
}

// Vite preview serves index.html with HTTP 200 for missing SPA routes.
// A successful HTTP status therefore does NOT establish an API or JSON body.
export function isJsonResponse(response) {
  if (!response?.ok) return false;
  const mime = (response.headers?.get('content-type') || '').split(';', 1)[0].trim().toLowerCase();
  return mime === 'application/json' || mime.endsWith('+json');
}

export function isViewerConfig(value) {
  return value !== null && typeof value === 'object'
    && typeof value.live === 'boolean' && typeof value.initial_policy === 'boolean';
}

export async function readShowcaseManifest(response) {
  if (!isJsonResponse(response)) {
    throw new Error('Static showcase.json missing or not JSON. Run: python scripts/prepare_showcase.py --policy showcase/champion.emupolicy && npm run build --prefix emu/viewer_src. Verify emu/viewer_src/dist/showcase.json exists.');
  }
  let value;
  try {
    value = await response.json();
  } catch (cause) {
    throw new Error('Invalid JSON in showcase.json', { cause });
  }
  return parseShowcaseManifest(value);
}

export function assertShowcasePolicyResponse(response) {
  if (!response.ok) throw new Error(`Showcase policy HTTP ${response.status}`);
  const mime = (response.headers?.get('content-type') || '').toLowerCase();
  if (mime.includes('text/html')) {
    throw new Error('Bundled .emupolicy file is missing; preview server returned HTML. Rebuild the showcase and check emu/viewer_src/dist/policies/champion.emupolicy.');
  }
}

// Pages reads just the reviewed artifact. The separate workstation build
// uses the local server explicitly and never falls back to another actor.
export async function loadLabActors(local, base, get = fetch) {
  const request = (path) => get(new URL(path, base), { cache: 'no-store' });
  if (local) {
    const response = await request('actors.json');
    if (!isJsonResponse(response)) throw Error('Local policy server unavailable');
    const actors = await response.json();
    if (!Array.isArray(actors) || !actors.length) throw Error('No local policies found');
    return { actors };
  }
  const manifest = await readShowcaseManifest(await request('showcase.json'));
  if (!manifest.trained || manifest.policy !== 'policies/champion.emupolicy') {
    throw Error('Expected the reviewed champion');
  }
  const response = await request(manifest.policy);
  assertShowcasePolicyResponse(response);
  const actor = parsePolicy(await response.text());
  if (actor.source?.run_name !== manifest.label || !(actor.source.step > 0)) {
    throw Error('The published policy does not match the release manifest');
  }
  return { actors: [actor], manifest };
}

export function actorName(actor) {
  return actor.gen3?.name || actor.source.run_name.replace(/^coach-/, 'Coach-');
}
