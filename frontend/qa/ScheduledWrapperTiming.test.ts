import { describe, expect, it } from "vitest";
import { scheduledTiming, formatScheduledDuration, type ScheduledAttempt } from "../src/components/dashboard/processReceipt";
const source = {kind:"ready", freshness:"current", receivedAt:"2026-12-24T15:00:00Z"} as const;
const now=Date.parse(source.receivedAt);
const record: ScheduledAttempt = {ok:true,status:"COMPLETED",source:"pythonanywhere_schedule_log",
 started_utc:"2026-12-24T07:55:07Z",finished_utc:"2026-12-24T09:00:08Z",rc:0,duration_seconds:3900.87,observed_at:source.receivedAt};
describe("Provider scheduled wrapper timing", () => {
 it("displays provider elapsed rather than inner process duration", () => {
  expect(scheduledTiming(record,source,now).seconds).toBe(3900.87);
  expect(formatScheduledDuration(3900.87)).toBe("1h 5m 1s");
  expect(formatScheduledDuration(57)).toBe("57s");
  expect(formatScheduledDuration(3256)).toBe("54m 16s");
 });
 it.each([null,{...record,source:"executor_receipt"},{...record,duration_seconds:6},{...record,rc:1},{...record,finished_utc:"2026-12-24T07:00:00Z"}])("rejects invalid or unrelated timing", attempt => {
  expect(scheduledTiming(attempt,source,now).seconds).toBeNull();
 });
 it("does not display stale or running duration", () => {
  expect(scheduledTiming(record,{...source,kind:"stale",freshness:"stale"},now).seconds).toBeNull();
  expect(scheduledTiming({...record,status:"RUNNING",finished_utc:null,duration_seconds:null,rc:null},source,now))
   .toEqual({start:record.started_utc,end:null,seconds:null});
  expect(scheduledTiming({...record,status:"RUNNING",finished_utc:null,duration_seconds:null,rc:null,
   observed_at:"2026-12-24T14:58:59Z"},source,now).start).toBeNull();
  expect(scheduledTiming({...record,status:"GUARDED_NO_ENTRY",rc:2,orders_submitted:3,reason_code:"executor_gate"},source,now).seconds).toBeNull();
 });
});
