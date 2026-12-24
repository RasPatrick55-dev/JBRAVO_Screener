import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import PythonAnywhereResources from "../src/components/dashboard/PythonAnywhereResources";

describe("Independent storage freshness", () => {
  it("does not display timestamp-less or invalid fresh percentages", () => {
    const html = renderToStaticMarkup(<PythonAnywhereResources resources={[
      {label:"File Storage",value:96,status:"fresh"},
      {label:"Postgres Storage",value:44,status:"fresh",captured_at:"invalid"},
    ]}/>);
    expect(html).not.toContain("96%");
    expect(html).not.toContain("44%");
    expect(html).not.toContain("bg-progress-fill");
    expect(html).toContain("Unknown");
  });
  it("flags high file usage only when current", () => {
    const html = renderToStaticMarkup(<PythonAnywhereResources resources={[
      {label:"File Storage",value:96,status:"fresh",captured_at:"2026-12-25T10:00:00Z"},
      {label:"Postgres Storage",value:94,status:"stale",captured_at:"2026-12-23T10:00:00Z"},
    ]}/>);
    expect(html).toContain("High file storage usage");
    expect(html).toContain("Last observed 94%");
  });
  it("distinguishes current CPU from prior storage observations and valid zero", () => {
    const stamp = "2026-12-25T10:00:00Z";
    const html = renderToStaticMarkup(<PythonAnywhereResources sourceStatus="partial" resources={[
      {label:"CPU Usage",value:0,status:"fresh",captured_at:stamp,age_seconds:10,max_age_seconds:86400},
      {label:"File Storage",value:96,status:"fresh",captured_at:stamp,age_seconds:90000,max_age_seconds:86400},
      {label:"Postgres Storage",value:35,status:"unknown",captured_at:stamp},
    ]}/>);
    expect(html).toContain(">0%");
    expect(html).toContain("Last observed 96%");
    expect(html).not.toContain("35%");
    expect(html).toContain("Current usage and quota unverified");
  });
});
