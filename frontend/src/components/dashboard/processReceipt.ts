import type { SourceResult } from "../ui/sourceState";

export type ProcessStatus = "COMPLETED" | "SKIPPED" | "FAILED" | "STALE" | "UNAVAILABLE" | "PENDING";

export type TaskEvidenceSource = Pick<SourceResult, "kind" | "freshness" | "receivedAt">;

export function taskEvidenceFreshness(source?: TaskEvidenceSource): "current" | "stale" | "unavailable" {
  if (source?.freshness === "stale" || source?.kind === "stale") return "stale";
  // A missing execution receipt can coexist with a valid scheduled attempt.
  // Therefore use transport freshness, then validate each nested record itself.
  if (source?.freshness === "current" && source.kind !== "loading" && source.receivedAt) return "current";
  return "unavailable";
}

export interface ScheduledAttempt {
  ok?: boolean;
  status?: string;
  source?: string;
  started_utc?: string | null;
  finished_utc?: string | null;
  rc?: number | null;
  duration_seconds?: number | null;
  observed_at?: string | null;
  reason_code?: string | null;
  orders_submitted?: number | null;
  release_attribution?: string | null;
}

export type ProcessReceipt = {
  last_scheduled_attempt?: ScheduledAttempt | null;
  last_execution_receipt?: ProcessReceipt | null;
  ok?: boolean;
  status?: string;
  source?: string | null;
  started_utc?: string | null;
  finished_utc?: string | null;
  duration_seconds?: number | null;
  rc?: number | null;
  stage_rcs?: Record<string, number | null>;
  stage_statuses?: Record<string, string>;
  process_health?: string | null;
  exit_reason?: string | null;
};

export function isCurrentReceipt(receipt: ProcessReceipt | null | undefined): boolean {
  return receipt?.source === "primary_receipt" || receipt?.source === "executor_receipt";
}

export function receiptStatus(receipt: ProcessReceipt | null | undefined, now = Date.now()): ProcessStatus | undefined {
  if (!isCurrentReceipt(receipt)) return undefined;
  if (!receipt?.ok) return "UNAVAILABLE";
  if (!/(?:Z|[+-]\d{2}:\d{2})$/.test(receipt.finished_utc ?? "")) return "UNAVAILABLE";
  const end = Date.parse(receipt.finished_utc ?? "");
  if (!Number.isFinite(end) || end > now) return "UNAVAILABLE";
  if (now - end > 86400000) return "STALE";
  if (receipt.status === "FAILED" || (receipt.rc !== null && receipt.rc !== undefined && receipt.rc !== 0)) return "FAILED";
  if (receipt.status === "PENDING") return "PENDING";
  if (receipt.status !== "COMPLETED" || receipt.rc !== 0) return "UNAVAILABLE";
  return receipt.source === "executor_receipt" && receipt.process_health === "skipped" ? "SKIPPED" : "COMPLETED";
}

export function processTone(status: ProcessStatus) {
  return status === "COMPLETED" ? "success" as const : status === "FAILED" ? "error" as const : "neutral" as const;
}

// Provider wrapper timing is independent of an inner process receipt and its
// order outcome. Never substitute the inner duration when schedule evidence is missing.
export function scheduledTiming(attempt: ScheduledAttempt | null | undefined, source: TaskEvidenceSource, now = Date.now()) {
  const empty = {start: null, end: null, seconds: null};
  if (taskEvidenceFreshness(source) !== "current" || attempt?.ok !== true ||
      attempt.source !== "pythonanywhere_schedule_log") return empty;
  const utc = (value: unknown) => typeof value === "string" && /(?:Z|[+-]00:00)$/.test(value) && Number.isFinite(Date.parse(value));
  const start = attempt.started_utc;
  const end = attempt.finished_utc;
  if (!utc(start) || Date.parse(start!) > now) return empty;
  const observed = attempt.observed_at;
  if (observed != null && (!utc(observed) || Date.parse(observed) > now || now-Date.parse(observed) > 86400000 ||
      Date.parse(observed) < Date.parse(start!))) return empty;
  if (attempt.status === "RUNNING" && end == null) {
    if (!utc(observed) || now-Date.parse(observed!) > 60000) return empty;
    return {start:start!, end:null, seconds:null};
  }
  if (!["COMPLETED","FAILED","GUARDED_NO_ENTRY"].includes(attempt.status ?? "") ||
      !utc(end) || Date.parse(end!) > now || Date.parse(end!) < Date.parse(start!) ||
      !Number.isInteger(attempt.rc) || (attempt.status === "COMPLETED" && attempt.rc !== 0) ||
      (attempt.status === "FAILED" && attempt.rc === 0)) return empty;
  if (observed != null && Date.parse(observed) < Date.parse(end!)) return empty;
  if (attempt.status === "GUARDED_NO_ENTRY" && (attempt.rc===0 || attempt.orders_submitted!==0 || !attempt.reason_code)) return empty;
  const delta = (Date.parse(end!) - Date.parse(start!)) / 1000;
  const elapsed = attempt.duration_seconds;
  if (typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0 || Math.abs(elapsed - delta) > 2) return empty;
  return {start: start!, end: end!, seconds: elapsed};
}

export function formatScheduledDuration(seconds: number | null) {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "--";
  const total = Math.round(seconds);
  const hours = Math.floor(total/3600), minutes = Math.floor((total%3600)/60), rest = total%60;
  return [hours ? hours+"h" : "", minutes ? minutes+"m" : "", rest || (!hours && !minutes) ? rest+"s" : ""].filter(Boolean).join(" ");
}
