// Prospective source-only verifier; not a lock generator or npm resolver.
import { readFileSync, lstatSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";

const digest = b => createHash("sha256").update(b).digest("hex");
const pinned = (name, bytes, sha) => {
  const b = readFileSync(new URL(name, import.meta.url));
  assert.equal(b.length, bytes); assert.equal(digest(b), sha);
  return b;
};
const fixture = JSON.parse(pinned("./PACKUMENTS.json", 4434,
  "9d6eb9520ae291b9a1dd5ef621bd2e2636ac5ee2966c14d9c903d6c8a019693b"));
const rootSuccess = pinned("./ROOT_SUCCESS.json", 547,
  "de5e9599360b9bd9c49327dbccc3b0e23da939165c6e380a626ab0f7813ca059");
const rootBundle = pinned("./ROOT_BUNDLE.json", 549,
  "4361ea40aff2db10c8fcffd62b0918b0da87969f9191087047b1de01f9071a1c");
const ordinary = ["paqiyd-neutral-main", "paqiyd-neutral-required", "paqiyd-neutral-optional"];
const version = name => fixture.packuments[name].versions["1.0.0"];
const absent = name => {
  try { lstatSync(name); throw new Error("UNEXPECTED_PATH"); }
  catch (e) { if (e.code !== "ENOENT") throw e; }
};
const fixedFile = (name, cap) => {
  const s = lstatSync(name);
  assert.ok(s.isFile() && !s.isSymbolicLink() && s.nlink === 1 && s.size <= cap);
  const b = readFileSync(name); assert.equal(b.length, s.size);
  return b;
};
const equalMap = (a, b) => assert.deepEqual(a ?? {}, b ?? {});
const noArchiveManifest = p => {
  for (const k of ["bundleDependencies", "bundledDependencies"]) {
    assert.ok(p[k] === undefined || p[k] === false || (Array.isArray(p[k]) && p[k].length === 0),
      "BUNDLED_DECLARATION");
  }
  // Registry/manifest shrinkwrap indicator(s) are not admissible in this lane.
  for (const k of ["hasShrinkwrap", "_hasShrinkwrap", "shrinkwrap", "_shrinkwrap", "npm-shrinkwrap.json"]) {
    assert.ok(!Object.prototype.hasOwnProperty.call(p, k), "SHRINKWRAP_DECLARATION");
  }
};
const noArchiveMetadata = names => {
  assert.equal(fixture.registry, "http://127.0.0.1:18743/");
  for (const name of names) {
    const p = version(name);
    assert.equal(p.name, name); assert.equal(p.version, "1.0.0");
    assert.equal(p.dist.tarball, fixture.registry + name + "/-/" + name + "-1.0.0.tgz");
    assert.match(p.dist.integrity, /^sha512-[A-Za-z0-9+/]+==$/);
    noArchiveManifest(p);
  }
};

try {
  assert.equal(process.version, "v26.15.1");
  assert.equal(process.argv.length, 3);
  const mode = process.argv[2];
  absent("node_modules");
  absent("npm-shrinkwrap.json");
  absent("FORBIDDEN-LIFECYCLE");
  if (mode === "--bundle-preflight") {
    assert.deepEqual(fixedFile("package.json", 4096), rootBundle);
    // Policy refusal BEFORE running npm install; not proof of npm's own behavior.
    absent("package-lock.json");
    noArchiveManifest(JSON.parse(rootBundle));
    noArchiveMetadata(fixture.scenarios.bundled);
    throw new Error("BUNDLE_GATE_DID_NOT_REFUSE");
  }
  assert.ok(mode === "--ordinary-preflight" || mode === "--verify-lock");
  noArchiveManifest(JSON.parse(rootSuccess));
  noArchiveMetadata(ordinary);
  assert.deepEqual(fixedFile("package.json", 4096), rootSuccess);
  if (mode === "--ordinary-preflight") {
    absent("package-lock.json");
    // Synthetic in-memory markers only; no new packument, archive or resolver.
    assert.throws(() => noArchiveManifest({ ...version(ordinary[1]), hasShrinkwrap: true }), /SHRINKWRAP_DECLARATION/);
    assert.throws(() => noArchiveManifest({ ...version(ordinary[1]), _hasShrinkwrap: true }), /SHRINKWRAP_DECLARATION/);
    assert.throws(() => noArchiveManifest({ ...version(ordinary[1]), "npm-shrinkwrap.json": true }), /SHRINKWRAP_DECLARATION/);
    console.log('{"status":"ORDINARY_METADATA_PREFLIGHT_OK","shrinkwrap_marker_refused":true}');
  } else {
  const lock = JSON.parse(fixedFile("package-lock.json", 65536));
  assert.equal(lock.lockfileVersion, 3);
  assert.equal(lock.name, "paqiyd-neutral-root");
  assert.equal(lock.version, "0.0.0");
  const paths = ["", ...ordinary.map(n => "node_modules/" + n)].sort();
  assert.deepEqual(Object.keys(lock.packages).sort(), paths);
  noArchiveManifest(lock.packages[""]);
  equalMap(lock.packages[""].dependencies, JSON.parse(rootSuccess).dependencies);
  equalMap(lock.packages[""].optionalDependencies, {});
  equalMap(lock.packages[""].devDependencies, {});
  for (const name of ordinary) {
    const metadata = version(name);
    const entry = lock.packages["node_modules/" + name];
    assert.equal(entry.version, "1.0.0");
    assert.equal(entry.resolved, metadata.dist.tarball);
    assert.equal(entry.integrity, metadata.dist.integrity);
    equalMap(entry.dependencies, metadata.dependencies);
    equalMap(entry.optionalDependencies, metadata.optionalDependencies);
    assert.ok(!entry.link && !entry.inBundle && !entry.bundled);
    noArchiveManifest(entry);
    if (name === "paqiyd-neutral-optional") {
      assert.equal(entry.optional, true);
      assert.deepEqual(entry.os, ["linux"]);
      assert.deepEqual(entry.cpu, ["x64"]);
    } else assert.notEqual(entry.optional, true);
  }
  console.log('{"status":"SYNTHETIC_LOCK_EXACT","packages":4,"compatible_optional_present":true}');
  }
} catch (e) {
  console.log(JSON.stringify({ status: "HOLD", reason: e.message === "BUNDLED_DECLARATION"
    ? "BUNDLED_DECLARATION_PRECHECK" : e.message === "SHRINKWRAP_DECLARATION"
      ? "SHRINKWRAP_DECLARATION_PRECHECK" : "LOCK_OR_SCOPE_MISMATCH" }));
  process.exitCode = 2;
}
