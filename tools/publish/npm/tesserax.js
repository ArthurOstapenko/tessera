#!/usr/bin/env node
// Runs the tesserax binary from this platform's package.
const { spawnSync } = require("node:child_process");
const path = require("node:path");

const pkg = `@kindlingai/tessera-${process.platform}-${process.arch}`;
const version = require("../package.json").version;

function fail(problem) {
  console.error(`tesserax: ${problem}`);
  // npx keeps an install that ran before the platform package was served.
  const npx = __dirname.match(/^(.*[\\/]_npx[\\/][^\\/]+)[\\/]/);
  if (npx) {
    console.error(`tesserax: if ${pkg}@${version} exists, delete ${npx[1]} and run npx again`);
  } else {
    console.error(`tesserax: if ${pkg}@${version} exists, reinstall @kindlingai/tessera`);
  }
  process.exit(1);
}

let found;
try {
  found = require.resolve(`${pkg}/package.json`);
} catch {
  fail(`no build for ${process.platform}-${process.arch} (${pkg} is not installed)`);
}
// A failed optional install lets Node find another version in a parent node_modules.
const have = require(found).version;
if (have !== version) {
  fail(`${pkg} is ${have} at ${path.dirname(found)}, but @kindlingai/tessera is ${version}`);
}
const dir = path.dirname(found);
const run = spawnSync(path.join(dir, "bin", "tesserax"), process.argv.slice(2), { stdio: "inherit" });
if (run.error) {
  console.error(`tesserax: ${run.error.message}`);
  process.exit(1);
}
process.exit(run.status ?? 1);
