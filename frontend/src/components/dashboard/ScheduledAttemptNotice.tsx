import EvidenceDetails from "./EvidenceDetails";
import { taskEvidenceFreshness, type ScheduledAttempt, type TaskEvidenceSource } from "./processReceipt";

export default function ScheduledAttemptNotice({ attempt, taskSource, compact = false }: { attempt?: ScheduledAttempt | null; taskSource?: TaskEvidenceSource; compact?: boolean }) {
  if (taskSource?.kind === "loading") return <p role="status" className="mt-3 text-[11px] text-secondary">Loading scheduled attempt and execution receipt. Their status is not yet known.</p>;
  const freshness = taskEvidenceFreshness(taskSource);
  const observed = Date.parse(attempt?.observed_at ?? "");
  const observedAge = Date.now()-observed;
  const observationStale = attempt?.observed_at != null &&
    (!Number.isFinite(observedAge) || observedAge < 0 || observedAge > (attempt.status==="RUNNING" ? 60000 : 86400000));
  const current = freshness === "current" && !observationStale;
  const status = current && attempt?.ok === true ? attempt.status || "UNKNOWN"
    : (freshness === "stale" || observationStale) && attempt?.ok === true ? "STALE EVIDENCE" : "UNAVAILABLE";
  if (compact) return <div className="mt-3 min-w-0 break-words text-xs text-secondary">
    <p>Last scheduled attempt: {status}</p>
    {attempt?.observed_at ? <p className="break-words">Provider observed: {attempt.observed_at}</p> : null}
    {!current ? <p role="status">{observationStale ? "Provider attempt observation expired; latest attempt unverified." : "Current attempt and receipt unknown."}</p> : null}
    {attempt?.ok === true && current ? <p className="break-all">{attempt.reason_code ? `Reason: ${attempt.reason_code} | ` : ""}Submitted: {attempt.orders_submitted ?? "unknown"}</p> : null}
    {attempt?.release_attribution === "unverified_historical_attempt" ? <p>Historical attempt; release unverified.</p> : null}
    <EvidenceDetails label="Scheduled attempt evidence">
      {!current ? <p>{observationStale ? "Provider attempt observation expired; inner receipt is separate." : `Task feed ${freshness}; current attempt and receipt availability are unknown.`}{taskSource?.receivedAt ? ` Last received: ${taskSource.receivedAt}.` : ""}</p> : null}
      {attempt?.ok === true ? <>
        {!current ? <p>{freshness === "stale" ? "Cached" : "Unverified retained"} attempt status: {attempt.status || "UNKNOWN"}. This does not establish the current result.</p> : null}
        <p>{attempt.started_utc || "Unknown start"} to {attempt.finished_utc || "Unknown finish"} | Exit code: {attempt.rc ?? "unknown"}</p>
        {!current ? <p>{attempt.reason_code ? `Reason: ${attempt.reason_code} | ` : ""}Submitted: {attempt.orders_submitted ?? "unknown"}</p> : null}
        <p>Source: {attempt.source || "unknown"}. {attempt.release_attribution === "unverified_historical_attempt" ? "Historical attempt; not verified against the current release." : ""}</p>
      </> : null}
    </EvidenceDetails>
  </div>;
  return <div className="mt-3 space-y-1 text-[11px] text-secondary">
    <p>Last scheduled attempt: {status}</p>
    {!current ? <p>{observationStale ? "Provider attempt observation expired; inner receipt is separate." : `Task feed ${freshness}; current attempt and receipt availability are unknown.`}{taskSource?.receivedAt ? ` Last received: ${taskSource.receivedAt}.` : ""}</p> : null}
    {attempt?.ok === true ? <>
      {!current ? <p>{freshness === "stale" ? "Cached" : "Unverified retained"} attempt status: {attempt.status || "UNKNOWN"}. This does not establish the current result.</p> : null}
      <p>{attempt.started_utc || "Unknown start"} to {attempt.finished_utc || "Unknown finish"} | Exit code: {attempt.rc ?? "unknown"}</p>
      <p>{attempt.reason_code ? `Reason: ${attempt.reason_code} | ` : ""}Submitted: {attempt.orders_submitted ?? "unknown"}</p>
      <p>Source: {attempt.source || "unknown"}. {attempt.release_attribution === "unverified_historical_attempt" ? "Historical attempt; not verified against the current release." : ""}</p>
    </> : null}
  </div>;
}
