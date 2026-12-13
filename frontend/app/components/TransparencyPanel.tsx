export interface DiagnosticTransparency {
  chunks: { id: string; score: number; snippet: string }[];
  served_by: string;
  chemicals_stripped: number;
  dosages_replaced: boolean;
}

export default function TransparencyPanel({ servedBy, transparency }: {
  servedBy: string;
  transparency?: DiagnosticTransparency | null;
}) {
  return (
    <div className="flex flex-col gap-2 text-sm text-slate-700">
      <span className="self-start rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold">
        served_by: {servedBy}
      </span>
      <details className="rounded-xl border border-slate-200 bg-white p-3">
        <summary className="cursor-pointer font-semibold">How was this answered?</summary>
        {transparency ? (
          <div className="mt-3 space-y-3">
            <p>Chemicals stripped by grounding: {transparency.chemicals_stripped}</p>
            <p>Dosages replaced with officer confirmation: {transparency.dosages_replaced ? "Yes" : "No"}</p>
            <p>Retrieved evidence (scores are retrieval relevance, not diagnosis confidence):</p>
            {transparency.chunks.length ? (
              <ul className="space-y-3">
                {transparency.chunks.map((chunk, index) => (
                  <li key={`${chunk.id}-${index}`} className="break-words rounded-lg bg-slate-50 p-2">
                    <p className="font-medium">{chunk.id} — raw reranker score: {chunk.score}</p>
                    <p className="mt-1">{chunk.snippet}</p>
                  </li>
                ))}
              </ul>
            ) : <p>No retrieved chunks available.</p>}
          </div>
        ) : <p className="mt-3">Provenance details are unavailable for this response.</p>}
      </details>
    </div>
  );
}
