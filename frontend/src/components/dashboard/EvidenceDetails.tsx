import type { ReactNode } from "react";

export default function EvidenceDetails({ label, children }: { label: string; children: ReactNode }) {
  return <details className="mt-2 min-w-0 max-w-full break-words text-xs text-secondary">
    <summary className="cursor-pointer rounded px-1 py-1 font-semibold underline decoration-dotted underline-offset-4 focus-visible:outline focus-visible:outline-2 focus-visible:outline-current">
      {label}
    </summary>
    <div className="mt-1 min-w-0 space-y-1 break-all sm:break-words">{children}</div>
  </details>;
}
