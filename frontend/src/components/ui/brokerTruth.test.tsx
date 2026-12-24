import {describe,it,expect} from "vitest";
import {renderToStaticMarkup} from "react-dom/server";
import SourceNotice from "./SourceNotice";
import ExecutionSummaryCard from "../execute/ExecutionSummaryCard";
import ExecuteTradesStatusCard from "../dashboard/ExecuteTradesStatusCard";
describe("paper broker availability and historical executor receipt",()=>{
 it("shows unavailable 401 without declaring empty",()=>{
  const html=renderToStaticMarkup(<SourceNotice label="Broker open orders" kind="unavailable" payload={{ok:false,source:"alpaca",source_detail:"http_401",rows:[]}}/>);
  expect(html).toContain("Broker authentication unavailable (HTTP 401)");
  expect(html).toContain("not a zero balance");
 });
 it("separates run counters from current fills",()=>{
  const html=renderToStaticMarkup(<ExecutionSummaryCard summary={{ok:true,last_run_utc:"2026-12-24T03:00:07-06:00",source:"postgres",submitted:2,filled:0}} isLoading={false} hasError={false}/>);
  expect(html).toContain("Filled at run");
  expect(html).toContain("Historical snapshot, not current fills");
  expect(html).toContain("Executor snapshot as of 2026-12-24T03:00:07-06:00");
 });
 it("does not show incomplete rolling fill activity as zero",()=>{
  const html=renderToStaticMarkup(<ExecuteTradesStatusCard lastRun={{date:"Dec24",start:"03:00",end:"03:00",duration:"7s"}} ordersPlaced={Number.NaN} totalValue={Number.NaN} successRate={Number.NaN} isCycleComplete={false} fillObservedAt="2026-12-24T14:41:34Z"/>);
  expect(html).toContain("Broker fill activity unavailable; this is not zero fills.");
  expect(html).toContain("Broker source observed: 2026-12-24T14:41:34Z");
 });
 it("allows genuinely verified zero activity",()=>{
  const html=renderToStaticMarkup(<ExecuteTradesStatusCard lastRun={{date:"Dec24",start:"03:00",end:"03:00",duration:"7s"}} ordersPlaced={0} totalValue={0} successRate={0} isCycleComplete={false}/>);
  expect(html).not.toContain("Broker fill activity unavailable");
 });
});
