// Prospective fixture only; never a public registry or package server.
import http from "node:http";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";

const raw = readFileSync(new URL("./PACKUMENTS.json", import.meta.url));
const digest = b => createHash("sha256").update(b).digest("hex");
if (raw.length !== 4434 || digest(raw) !== "9d6eb9520ae291b9a1dd5ef621bd2e2636ac5ee2966c14d9c903d6c8a019693b") {
  throw new Error("HOLD_FIXTURE_PIN");
}
const fixture = JSON.parse(raw);
if (fixture.registry !== "http://127.0.0.1:18743/" || fixture.expectedSeedRequests.length !== 7) {
  throw new Error("HOLD_FIXTURE_SCOPE");
}

let count = 0, denied = 0, finished = false;
const served = [];
const server = http.createServer({ maxHeaderSize: 16384, requestTimeout: 5000 }, (req, res) => {
  const expected = fixture.expectedSeedRequests[count];
  // Deliberately require the full packument representation; no alias,
  // abbreviated response, unknown endpoint, authentication or tarball body.
  const valid = !finished && req.method === "GET"
    && req.headers.host === "127.0.0.1:18743"
    && req.headers.accept === "application/json"
    && req.headers.authorization === undefined && req.headers.cookie === undefined
    && req.headers["transfer-encoding"] === undefined
    && (req.headers["content-length"] === undefined || req.headers["content-length"] === "0")
    && typeof expected === "string" && req.url === "/" + expected;
  if (!valid) {
    denied++;
    res.writeHead(404, { "Content-Type": "application/json", "Connection": "close" });
    res.end('{"error":"HOLD_UNEXPECTED_REQUEST"}', () => close("HOLD_REQUEST"));
    return;
  }
  const body = Buffer.from(JSON.stringify(fixture.packuments[expected]));
  count++;
  served.push({ name: expected, bytes: body.length, sha256: digest(body) });
  res.writeHead(200, {
    "Content-Type": "application/json",
    "Content-Length": body.length,
    "Cache-Control": "public, max-age=3600",
    "ETag": '"' + digest(body) + '"',
    "Connection": "close",
  });
  res.end(body, () => {
    if (count === fixture.expectedSeedRequests.length) close("SEED_METADATA_ONLY_COMPLETE");
  });
});

function close(status) {
  if (finished) return;
  finished = true;
  clearTimeout(deadline);
  const ok = status === "SEED_METADATA_ONLY_COMPLETE"
    && count === 7 && denied === 0;
  server.close(() => {
    console.log(JSON.stringify({ status: ok ? status : "HOLD", metadata_responses: count, denied_requests: denied,
      archive_responses: 0, served }));
    process.exitCode = ok ? 0 : 2;
  });
  if (!ok) server.closeAllConnections();
}
const deadline = setTimeout(() => close("HOLD_DEADLINE"), 90000);
server.on("error", () => {
  clearTimeout(deadline);
  console.log('{"status":"HOLD_BIND","archive_responses":0}');
  process.exitCode = 2;
});
server.listen(18743, "127.0.0.1", () => console.log('{"status":"SEED_LISTENING_LOOPBACK_ONLY"}'));
