// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

import PipelineStatusCard from "./PipelineStatusCard";
import ExecuteTradesStatusCard from "./ExecuteTradesStatusCard";
import MonitoringPositionsCard from "./MonitoringPositionsCard";
import LatestLogsTable from "./LatestLogsTable";

const lastRun = {date:"Dec 24, 2026", start:"03:45 UTC", end:"--", duration:"--"};
const source = {kind:"stale" as const, freshness:"stale" as const};
const documentFor = (html: string) => new DOMParser().parseFromString(html, "text/html");
const visibleText = (document: Document) => {
  const body = document.body.cloneNode(true) as HTMLElement;
  body.querySelectorAll("details:not([open])").forEach(details =>
    Array.from(details.children).filter(c => c.tagName !== "SUMMARY").forEach(c => c.remove()));
  return body.textContent || "";
};

describe("dashboard compact evidence disclosures", () => {
  it("keeps pipeline stale status visible and preserves detail without repeating it above the fold", () => {
    const doc = documentFor(renderToStaticMarkup(<PipelineStatusCard lastRun={lastRun}
      subprocess={{screener:"OK",backTester:"OK",metrics:"OK"}} isLive taskSource={source}/>));
    const visible = visibleText(doc);
    expect(visible).toContain("STALE");
    expect(visible).toContain("readiness unknown");
    expect(visible).not.toContain("Retained dates");
    expect(doc.querySelector("details:not([open])")?.textContent).toContain("Retained dates do not establish current readiness");
  });
  it("keeps unavailable fills and stale attempt warnings visible, retains observed/window evidence", () => {
    const doc = documentFor(renderToStaticMarkup(<ExecuteTradesStatusCard lastRun={lastRun}
      ordersPlaced={NaN} totalValue={NaN} successRate={NaN} isCycleComplete={false} taskSource={source}
      fillObservedAt="2026-12-24T13:00:00Z" fillWindowSince="2026-12-23T13:00:00Z" fillWindowUntil="2026-12-24T13:00:00Z"/>));
    const visible = visibleText(doc);
    expect(visible).toContain("Broker fills, not orders.");
    expect(visible).toContain("this is not zero fills");
    expect(visible).toContain("Current attempt and receipt unknown.");
    expect(visible).not.toContain("$0.00");
    expect(visible).not.toContain("Verified UTC window");
    expect(doc.body.textContent).toContain("2026-12-23T13:00:00Z to 2026-12-24T13:00:00Z");
    expect(doc.querySelectorAll("details:not([open])")).toHaveLength(2);
  });
  it("distinguishes unknown exposure from successful empty while retaining position evidence", () => {
    const doc = documentFor(renderToStaticMarkup(<MonitoringPositionsCard positions={[]} available={false} sourceStatus="unavailable"/>));
    expect(visibleText(doc)).toContain("EXPOSURE UNKNOWN");
    expect(visibleText(doc)).toContain("Alpaca: unavailable");
    expect(visibleText(doc)).not.toContain("$0.00");
    expect(doc.querySelector("details:not([open])")?.textContent).toContain("Observed UTC: unknown");
  });
  it("keeps row provenance visible and source receipts collapsed with a responsive long-script filter", () => {
    const long = "LONG_SOURCE_".repeat(25);
    const doc = documentFor(renderToStaticMarkup(<LatestLogsTable notice="Log sample unavailable"
      rows={[{dateTime:"--", script:long, text:long, provenanceLabel:"Simulation: runtime unverified"}]}
      receipts={[{source:long, observed_at:"2026-12-24T13:00:00Z"}]}/>));
    expect(visibleText(doc)).toContain("not broker fills");
    expect(visibleText(doc)).toContain("runtime unverified");
    expect(visibleText(doc)).toContain("Log sample unavailable");
    expect(visibleText(doc)).not.toContain("Fetched:");
    expect(doc.querySelector("details:not([open])")?.textContent).toContain("Fetched:");
    expect(doc.querySelector("select")?.className).toContain("min-w-0 max-w-full");
    expect(doc.querySelector("td[title]")).toBeNull();
    expect(doc.querySelector(`span[title="${long}"]`)?.className).toContain("break-all");
  });
});
