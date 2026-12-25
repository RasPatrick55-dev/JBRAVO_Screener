import { describe, it, expect } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assets from "../src/components/ui/stockLogoAssets.json";

// These nine provider-permitted product self-hosting files are provided only through the
// separately qualified private deployment overlay, not redistributed in Git.
const privateOverlaySymbols = new Set(["ARDT", "ERAS", "PRME", "PTCT", "SIBN", "SKWD", "THC", "V", "WING"]);
const requirePrivate = process.env.JBRAVO_REQUIRE_PRIVATE_LOGOS === "1";

describe("Stored Logo.dev asset byte contract", () => {
  it("covers exactly the 33 observed ticker mappings without duplicate paths", () => {
    const expected="ALGT AMC APH ARDT AVT CRC CRM DT ELAN ENVA ERAS ETSY FULT GDS IESC MOD MUR PATH PRME PTCT RTX RYTM SGI SHLS SIBN SKWD STRL THC V WING WMG WULF YPF".split(" ");
    expect(Object.keys(assets).sort()).toEqual(expected);
    expect(new Set(Object.values(assets).map(asset=>asset.src)).size).toBe(33);
  });
  for (const [ticker,asset] of Object.entries(assets)) {
    it(`verifies ${ticker} exact provider ticker binding and source metadata`, () => {
      expect(asset.src).toBe(`/assets/company-logos/${ticker}-${asset.sha256}.png`);
      expect(asset.ticker).toBe(ticker);expect(asset.resolution.value).toBe(ticker);
      expect(asset.resolution.type).toBe("ticker");expect(asset.provider).toBe("Logo.dev");
      expect(asset.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(asset.providerEtag).toMatch(/^[a-f0-9]{64}$/);
      expect(asset).not.toHaveProperty("name");expect(asset).not.toHaveProperty("domain");
      expect(JSON.stringify(asset)).not.toMatch(/https:|token=|sk_|signed_url/i);
    });
    const file="public"+asset.src;
    const omittedPrivateAsset=privateOverlaySymbols.has(ticker) && !existsSync(file) && !requirePrivate;
    it.skipIf(omittedPrivateAsset)(`verifies ${ticker} PNG bytes and dimensions (private overlay required for deployment)`, () => {
      const bytes=readFileSync(file);
      expect(createHash("sha256").update(bytes).digest("hex")).toBe(asset.sha256);
      expect(bytes.subarray(0,8).toString("hex")).toBe("89504e470d0a1a0a");
      expect(bytes.readUInt32BE(16)).toBe(asset.width);
      expect(bytes.readUInt32BE(20)).toBe(asset.height);
    });
  }
  it("requires all 33 exact assets when deployment qualification is requested", () => {
    if (requirePrivate) {
      expect(Object.values(assets).filter(asset=>existsSync("public"+asset.src))).toHaveLength(33);
    } else {
      expect(Object.entries(assets).filter(([ticker,asset])=>!privateOverlaySymbols.has(ticker) && !existsSync("public"+asset.src))).toHaveLength(0);
    }
  });
  it("binds deployed PNG bytes and dimensions to the manifest content hash", () => {
    const bytes=readFileSync("public"+assets.STRL.src);
    expect(createHash("sha256").update(bytes).digest("hex")).toBe(assets.STRL.sha256);
    expect(bytes.length).toBe(5535);
    expect(bytes.subarray(0,8).toString("hex")).toBe("89504e470d0a1a0a");
    expect(bytes.readUInt32BE(16)).toBe(256);expect(bytes.readUInt32BE(20)).toBe(256);
    expect(assets.STRL.src).toContain(assets.STRL.sha256);
  });
});
