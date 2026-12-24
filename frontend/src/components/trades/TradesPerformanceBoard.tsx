import TradeSymbol from "./TradeSymbol";
import { useMemo, type ReactNode } from "react";
import { formatSignedCurrency } from "../dashboard/formatters";
import type { RangeKey, RangeRowMetrics } from "./types";

interface TradesPerformanceBoardProps {
  rows: RangeRowMetrics[];
  isLoading?: boolean;
  statusMessage?: string | null;
  sourceNote?: string;
  sourceDetails?: ReactNode;
  gross?: boolean;
  unknownLabel?: string;
}

const percentFormatter = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const numberFormatter = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

const rangeOrder: Record<RangeKey, number> = {
  d: 0,
  w: 1,
  m: 2,
  y: 3,
  all: 4,
};

// Concise calendar headings; the validated original period label remains in
// the performance evidence disclosure. No date/range calculations change.
export function compactPeriodLabel(label?: string): string | undefined {
  if (!label) return undefined;
  const match = /^(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2}) \| America\/New_York \|/.exec(label);
  if (!match) return label.includes("unavailable") ? "Calendar unavailable" : label;
  if ([match[1],match[2]].some(value => !Number.isFinite(Date.parse(value+"T00:00:00Z")) || new Date(value+"T00:00:00Z").toISOString().slice(0,10) !== value)) return label;
  const format = new Intl.DateTimeFormat("en-US",{month:"short",day:"numeric",timeZone:"UTC"});
  return `${format.format(new Date(match[1]+"T00:00:00Z"))}–${format.format(new Date(match[2]+"T00:00:00Z"))} ET`;
}

const metricLabelClass = "font-arimo text-[10px] font-semibold uppercase tracking-[0.08em] text-secondary";

const plToneClass = (value: number | null): string => {
  if (value === null) return "text-primary";
  if (value > 0) {
    return "jbravo-text-success";
  }
  if (value < 0) {
    return "jbravo-text-error";
  }
  return "text-primary";
};

function MobileMetric({ label, value, toneClass = "text-primary" }: { label: string; value: ReactNode; toneClass?: string }) {
  return (
    <div className="min-w-0 rounded-md px-2.5 py-2 jbravo-panel-inner jbravo-panel-inner-cyan">
      <p className={metricLabelClass}>{label}</p>
      <p className={`break-words font-cousine mt-1 text-sm font-bold tabular-nums ${toneClass}`}>{value}</p>
    </div>
  );
}

export default function TradesPerformanceBoard({
  rows,
  isLoading = false,
  statusMessage = null,
  sourceNote,
  sourceDetails,
  gross = false,
  unknownLabel = "--",
}: TradesPerformanceBoardProps) {
  const compact = sourceDetails !== undefined;
  const currency = (value: number | null) => value === null ? unknownLabel : formatSignedCurrency(value);
  const sortedRows = useMemo(
    () => [...rows].sort((left, right) => rangeOrder[left.key] - rangeOrder[right.key]),
    [rows]
  );

  return (
    <section className="min-w-0 max-w-full rounded-2xl p-md shadow-card jbravo-panel jbravo-panel-cyan" aria-label="Performance board">
      {sourceDetails ?? <h2 className="sr-only">Performance board</h2>}
      {sourceNote ? <p className="mb-2 text-xs text-secondary" role="status">{sourceNote}</p> : null}

      <div className="sm:hidden">
        {isLoading ? (
          <div className="space-y-2">
            {Array.from({ length: 5 }).map((_, index) => (
              <div
                key={`perf-mobile-skeleton-${index}`}
                className="rounded-xl px-3 py-3 jbravo-panel-inner jbravo-panel-inner-cyan"
              >
                <div className="h-5 w-full animate-pulse rounded bg-slate-200/80 dark:bg-slate-700/70" />
              </div>
            ))}
          </div>
        ) : null}

        {!isLoading && sortedRows.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 px-4 py-6 text-center text-sm text-secondary dark:border-slate-700">
            {statusMessage ?? "No trade performance metrics yet."}
          </div>
        ) : null}

        {!isLoading && sortedRows.length > 0 ? (
          <div className="overflow-hidden rounded-xl jbravo-panel-inner jbravo-panel-inner-cyan">
            {sortedRows.map((row) => (
              <article key={`perf-mobile-${row.key}`} className="border-b border-slate-200/70 px-3 py-3 last:border-b-0 dark:border-slate-700/70">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="font-arimo text-xs font-semibold uppercase tracking-[0.08em] text-secondary">{row.label}</h3>
                  <span className="font-cousine text-xs font-semibold tabular-nums text-primary">
                    {row.tradesCount === null ? unknownLabel : numberFormatter.format(row.tradesCount)} {gross && compact ? "INCLUDED" : "TRADES"}
                  </span>
                </div>

                {row.periodLabel ? <p className="text-xs text-secondary">{compact ? compactPeriodLabel(row.periodLabel) : row.periodLabel}</p> : null}
                {gross && row.coverage ? <p className="text-xs text-secondary">{row.coverage.excluded ? `${row.coverage.excluded} excluded` : ""}{row.coverage.excluded && row.coverage.unknown ? " · " : ""}{row.coverage.unknown ? `${row.coverage.unknown} unknown` : ""}</p> : null}
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <MobileMetric label={gross ? compact ? "Gross Win Rate" : "Gross Win Rate (known)" : "Win Rate"} value={row.winRatePct === null ? unknownLabel : `${percentFormatter.format(row.winRatePct)}%`} />
                  <MobileMetric
                    label={gross ? compact ? "Gross P/L" : "Known Gross P/L" : "Total P/L"}
                    value={currency(row.totalPL)}
                    toneClass={plToneClass(row.totalPL)}
                  />
                  <MobileMetric
                    label={gross ? compact ? "Best" : "Best Gross Trade" : "Top Trade"}
                    value={row.topTrade.pl === null ? unknownLabel : compact ? <><TradeSymbol symbol={row.topTrade.symbol}/> <span>{currency(row.topTrade.pl)}</span></> : row.topTrade.symbol+" "+currency(row.topTrade.pl)}
                    toneClass={plToneClass(row.topTrade.pl)}
                  />
                  <MobileMetric
                    label={gross ? compact ? "Worst" : "Worst Gross Trade" : "Worst Loss"}
                    value={row.worstLoss.pl === null ? unknownLabel : compact ? <><TradeSymbol symbol={row.worstLoss.symbol}/> <span>{currency(row.worstLoss.pl)}</span></> : row.worstLoss.symbol+" "+currency(row.worstLoss.pl)}
                    toneClass={plToneClass(row.worstLoss.pl)}
                  />
                </div>
              </article>
            ))}
          </div>
        ) : null}
      </div>

      <div className="hidden overflow-auto sm:block">
        <table className="w-full table-fixed">
          <colgroup>
            <col className="w-[15%]" />
            <col className="w-[14%]" />
            <col className="w-[16%]" />
            <col className="w-[21%]" />
            <col className="w-[21%]" />
            <col className="w-[13%]" />
          </colgroup>
          <thead className="sticky top-0 z-10 bg-surface">
            <tr className="font-arimo text-[10px] font-semibold uppercase tracking-[0.08em] text-secondary">
              <th scope="col" className="px-2 py-1.5 text-center">
                Range
              </th>
              <th scope="col" className="px-2 py-1.5 text-center">
                {gross ? "Gross Win Rate" : "Win Rate"}
              </th>
              <th scope="col" className="px-2 py-1.5 text-center">
                {gross ? compact ? "Gross P/L" : "Known Gross P/L" : "Total P/L"}
              </th>
              <th scope="col" className="px-2 py-1.5 text-center">
                {gross ? compact ? "Best" : "Best Gross Trade" : "Top Trade"}
              </th>
              <th scope="col" className="px-2 py-1.5 text-center">
                {gross ? compact ? "Worst" : "Worst Gross Trade" : "Worst Loss"}
              </th>
              <th scope="col" className="px-2 py-1.5 text-center">
                {gross && compact ? "Included" : "Trades"}
              </th>
            </tr>
          </thead>
          <tbody>
            {isLoading
              ? Array.from({ length: 5 }).map((_, index) => (
                  <tr key={`perf-skeleton-${index}`}>
                    <td
                      colSpan={6}
                      className="rounded-xl jbravo-panel-inner jbravo-panel-inner-cyan px-3 py-3"
                    >
                      <div className="h-5 w-full animate-pulse rounded bg-slate-200/80 dark:bg-slate-700/70" />
                    </td>
                  </tr>
                ))
              : null}

            {!isLoading && sortedRows.length === 0 ? (
              <tr>
                <td
                  colSpan={6}
                  className="rounded-xl border border-dashed border-slate-300 px-4 py-6 text-center text-sm text-secondary dark:border-slate-700"
                >
                  {statusMessage ?? "No trade performance metrics yet."}
                </td>
              </tr>
            ) : null}

            {!isLoading
              ? sortedRows.map((row) => {
                  const totalTone = plToneClass(row.totalPL);
                  const topTone = plToneClass(row.topTrade.pl);
                  const worstTone = plToneClass(row.worstLoss.pl);
                  return (
                    <tr key={row.key} className="align-middle border-b border-slate-200/70 dark:border-slate-700/70">
                      <th
                        scope="row"
                        className="font-arimo px-2 py-2.5 text-center text-xs font-semibold uppercase tracking-[0.08em] text-secondary"
                      >
                        {row.label}
                        {row.periodLabel ? <p className="mt-1 text-[10px] font-normal normal-case text-secondary">{compact ? compactPeriodLabel(row.periodLabel) : row.periodLabel}</p> : null}
                      </th>
                      <td className="px-2 py-2.5 text-center">
                        {!gross ? <p className={metricLabelClass}>Win Rate</p> : null}
                        <p className={`font-cousine ${gross ? "" : "mt-1 "}text-sm font-bold text-primary tabular-nums`}>
                          {row.winRatePct === null ? unknownLabel : `${percentFormatter.format(row.winRatePct)}%`}
                        </p>
                      </td>
                      <td className="px-2 py-2.5 text-center">
                        {!gross ? <p className={metricLabelClass}>Total P/L</p> : null}
                        <p className={`font-cousine ${gross ? "" : "mt-1 "}text-sm font-bold tabular-nums ${totalTone}`}>
                          {currency(row.totalPL)}
                        </p>
                      </td>
                      <td className="px-2 py-2.5 text-center">
                        {!gross ? <p className={metricLabelClass}>Top Trade</p> : null}
                        <p className={`font-cousine ${gross ? "" : "mt-1 "}text-sm font-bold text-primary tabular-nums`}>
                          {row.topTrade.pl !== null ? compact ? <><TradeSymbol symbol={row.topTrade.symbol}/>{" "}</> : row.topTrade.symbol+" " : ""}
                          <span className={topTone}>{currency(row.topTrade.pl)}</span>
                        </p>
                      </td>
                      <td className="px-2 py-2.5 text-center">
                        {!gross ? <p className={metricLabelClass}>Worst Loss</p> : null}
                        <p className={`font-cousine ${gross ? "" : "mt-1 "}text-sm font-bold text-primary tabular-nums`}>
                          {row.worstLoss.pl !== null ? compact ? <><TradeSymbol symbol={row.worstLoss.symbol}/>{" "}</> : row.worstLoss.symbol+" " : ""}
                          <span className={worstTone}>{currency(row.worstLoss.pl)}</span>
                        </p>
                      </td>
                      <td className="font-cousine px-2 py-2.5 text-center text-sm font-bold text-primary tabular-nums">
                        {!gross ? <p className={metricLabelClass}>Trades</p> : null}
                        <p className={gross ? undefined : "mt-1"}>{row.tradesCount === null ? unknownLabel : numberFormatter.format(row.tradesCount)}</p>
                        {gross && row.coverage ? <small className="text-secondary">{row.coverage.excluded} excluded / {row.coverage.unknown} unknown</small> : null}
                      </td>
                    </tr>
                  );
                })
              : null}
          </tbody>
        </table>
      </div>
    </section>
  );
}
