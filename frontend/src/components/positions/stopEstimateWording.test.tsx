import {describe,it,expect} from "vitest";
import {renderToStaticMarkup} from "react-dom/server";
import PositionsTab from "./PositionsTab";
import PositionRow,{PositionRowMobile} from "./PositionRow";
const data={symbol:"TEST",logoUrl:"",shares:2,entryPrice:100,currentPrice:104,openPL:8,daysHeld:null,trailingStop:103,capturedPL:6};
describe("stop estimate display semantics",()=>{
 it("distinguishes mark P/L from a provided hypothetical gross stop estimate in desktop and mobile",()=>{
   for (const html of [renderToStaticMarkup(<PositionRow {...data}/>),renderToStaticMarkup(<PositionRowMobile {...data}/>)]) {
    expect(html).toContain("+$8.00"); expect(html).toContain("+$6.00");
   }
   const html=renderToStaticMarkup(<PositionsTab positions={[data]} summary={{totalShares:2,totalOpenPL:8,avgDaysHeld:null,totalCapturedPL:6}} logs={[]}/>);
   expect(html).toContain("Est. P/L at stop");
   expect(html).toContain("estimated gross profit or loss");
   expect(html).toContain("not realized or guaranteed");
   expect(html).toContain("regular-hours-only stop does not protect extended-hours fills");
   expect(html).not.toContain("Captured P/L");
 });
 it("missing stop estimate remains unknown and is not computed from current price",()=>{
   const unknown={...data,trailingStop:null,capturedPL:null};
   const html=renderToStaticMarkup(<PositionsTab positions={[unknown]} summary={{totalShares:2,totalOpenPL:8,avgDaysHeld:null,totalCapturedPL:null}} logs={[]}/>);
   expect(html).toContain("+$8.00");
   expect(html).not.toContain("+$6.00");
   expect(html).not.toContain("$0.00");
   expect(html).toContain("Missing stop data is unavailable");
   expect(html).toContain("--");
 });
});
