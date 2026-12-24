import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import PythonAnywhereTasksTable, { scheduleTimes, scheduledTaskRows } from "../src/components/dashboard/PythonAnywhereTasksTable";

const daily = (time: string) => ({ name: "Producer", frequency: "Daily", time });

describe("provider schedule time zones", () => {
  it("anchors winter midnight wrap to provider observation UTC date", () => {
    expect(scheduleTimes(daily("01:20 UTC"), "2026-12-24T12:00:00Z")).toEqual({
      utc: "01:20 UTC", eastern: "20:20 ET (previous day)", central: "19:20 CT (previous day)",
    });
  });
  it("uses summer offset and keeps same-day times distinct", () => {
    expect(scheduleTimes(daily("07:55 UTC"), "2026-07-24T12:00:00Z")).toEqual({
      utc: "07:55 UTC", eastern: "03:55 ET", central: "02:55 CT",
    });
  });
  it("applies each zone's DST transition at its actual scheduled instant", () => {
    const observation = "2026-03-08T12:00:00Z";
    expect(scheduleTimes(daily("07:15 UTC"), observation)).toEqual({
      utc: "07:15 UTC", eastern: "03:15 ET", central: "01:15 CT",
    });
    expect(scheduleTimes(daily("08:15 UTC"), observation)).toEqual({
      utc: "08:15 UTC", eastern: "04:15 ET", central: "03:15 CT",
    });
    expect(scheduleTimes(daily("07:15 UTC"), "2026-11-01T12:00:00Z")).toEqual({
      utc: "07:15 UTC", eastern: "02:15 ET", central: "01:15 CT",
    });
  });
  it("preserves hourly minute, including when no anchor exists", () => {
    expect(scheduleTimes({ name: "Hourly", frequency: "Hourly", time: "**:15 UTC" })).toEqual({
      utc: "**:15 UTC", eastern: "Every hour :15 ET", central: "Every hour :15 CT",
    });
  });
  it("does not assign an invented time to Always-on", () => {
    expect(scheduleTimes({ name: "Monitor", frequency: "Always-on", time: "Not scheduled" })).toEqual({
      utc: "Not scheduled", eastern: "Not scheduled", central: "Not scheduled",
    });
  });
  it.each([null, "bad", "2026-12-24T12:00:00"])("withholds fixed local times without a timezone-qualified anchor", observedAt => {
    expect(scheduleTimes(daily("03:45 UTC"), observedAt)).toEqual({
      utc: "03:45 UTC", eastern: "Unknown", central: "Unknown",
    });
  });
  it.each(["24:01 UTC", "03:60 UTC", "3:45 UTC", "03:45 ET", "Unknown"])("rejects malformed or non-UTC time %s", time => {
    expect(scheduleTimes(daily(time), "2026-12-24T12:00:00Z")).toEqual({
      utc: "Unknown", eastern: "Unknown", central: "Unknown",
    });
  });
  it("renders stacked, wrapping times in one schedule cell on narrow screens, without a scroll container", () => {
    const rows = scheduledTaskRows({ ok:true, tasks:[daily("01:20 UTC")] });
    const html = renderToStaticMarkup(<PythonAnywhereTasksTable rows={rows} observedAt="2026-12-24T12:00:00Z"/>);
    expect(html).toContain("UTC</dt><dd");
    expect(html).toContain("ET</dt><dd");
    expect(html).toContain("CT</dt><dd");
    expect(html).toContain("20:20 ET (previous day)");
    expect(html).toContain("19:20 CT (previous day)");
    expect(html).toContain("grid-cols-[auto_minmax(0,1fr)]");
    expect(html).toContain("break-words");
    expect(html).toContain("sm:table-cell");
    expect(html).not.toContain("overflow-x-auto");
    expect(html).toContain("not next-run forecasts");
  });
});
