// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import {renderToStaticMarkup} from "react-dom/server";
import TradesLeaderboard from "./TradesLeaderboard";
import {stockLogoAssetSource} from "../ui/StockLogo";
const symbols=["ARDT","STRL","ETSY","RTX","DT","YPF","SGI","FULT","MOD","V","THC","ZZZZ"];
describe("fixed leaderboard logo containing block",()=>{
 for(const range of ["all","y"] as const)for(const mode of ["winners","losers"] as const)it(range+" "+mode,()=>{
  const html=renderToStaticMarkup(<TradesLeaderboard gross rows={symbols.map((symbol,i)=>({symbol,rank:i+1,pl:mode==="winners"?i+1:-i-1}))} selectedRange={range} mode={mode} onModeChange={()=>{}} onRangeChange={()=>{}}/>);
  const d=new DOMParser().parseFromString(html,"text/html");
  const logos=[...d.querySelectorAll('tbody [role="img"]')];
  expect(logos).toHaveLength(12);
  for(const [i,l] of logos.entries()){
   expect(l.parentElement?.classList.contains("flex")).toBe(true);
   expect(l.parentElement?.classList.contains("flex-wrap")).toBe(true);
   expect(l.classList.contains("w-8")).toBe(true);expect(l.classList.contains("h-8")).toBe(true);
   expect(l.classList.contains("flex-shrink-0")).toBe(true);
   expect(l.parentElement?.classList.contains("scale-90")).toBe(false);
   const img=l.querySelector("img"),expected=stockLogoAssetSource(symbols[i]);
   expect(img?.getAttribute("src")??null).toBe(expected);
   if(expected){expect(img?.classList.contains("absolute")).toBe(true);expect(img?.classList.contains("inset-0")).toBe(true);}
   else {expect(l.getAttribute("aria-label")).toContain("ticker; logo unavailable");expect(l.textContent).toContain("ZZZZ");}
  }
  expect(d.querySelector("h3")?.textContent).toBe(mode==="winners"?"TOP GROSS WINNERS":"TOP GROSS LOSERS");
  expect(d.querySelectorAll('a[href="https://logo.dev"]')).toHaveLength(1);
 });
});
