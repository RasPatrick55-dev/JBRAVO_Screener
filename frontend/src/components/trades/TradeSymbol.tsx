import StockLogo from "../ui/StockLogo";

// The Trades cohort is private account data. Use verified same-origin assets
// only, with a ticker tile if the provider export is missing or fails.
export default function TradeSymbol({symbol}:{symbol:string}) {
  const known = /^[A-Z0-9][A-Z0-9./^\-]{0,31}$/.test(symbol) && symbol.toUpperCase() !== "UNKNOWN";
  return <span className="inline-flex max-w-full min-w-0 items-center gap-1.5 align-middle">
    {known ? <StockLogo symbol={symbol} localOnly/> : null}
    <span className="min-w-0 break-all">{symbol}</span>
  </span>;
}
