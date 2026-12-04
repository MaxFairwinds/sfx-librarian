// The backend serves the built UI itself on its own port; from Vite or the Tauri shell we call it cross-origin.
// (Vite dev server is port 1420; the Tauri window is not http at all.)
export const API = location.protocol.startsWith("http") && location.port !== "1420" ? "" : "http://127.0.0.1:47810";

export interface Row {
  id: number; path: string; name: string; ext: string;
  duration: number | null; sample_rate: number | null; bit_depth: number | null; channels: number | null;
  cat_id: string | null; category: string | null; subcategory: string | null; fx_name: string | null;
  description: string | null; keywords: string | null; creator: string | null;
  source_id: number | null; library: string | null; commercial_use: number | null;
  fav: number; used: number; error: string | null;
  match_start?: number | null; similarity?: number; user_edited?: number | null; used_in?: string | null;
}
export interface SearchResult { total: number; mode: "browse" | "all" | "any" | "error" | "hybrid" | "similar"; results: Row[] }
export interface Library {
  id: number; name: string; vendor: string | null; license_type: string | null;
  commercial_use: number | null; access_ends: string | null; notes: string | null; n: number; expired: number | null;
}
export interface Collection { id: number; name: string; n: number }
export interface Facets {
  categories: { name: string; n: number }[]; libraries: Library[];
  sample_rates: { v: number; n: number }[]; collections: Collection[];
}
export interface Status {
  embeddings: { model: string | null; embedded: number; total: number; ready: boolean; loading: boolean; error: string | null };
  files: number; roots: { id: number; path: string; source: string }[]; drag_icon: string;
  scan: { running: boolean; phase: string | null; root: string | null; done: number; total: number; error: string | null };
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, init);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return r.json();
}
const json = (method: string, body?: unknown): RequestInit =>
  ({ method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  search: (params: Record<string, string | number | boolean | null | undefined>, signal?: AbortSignal) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== "" && v !== false) qs.set(k, String(v));
    return req<SearchResult>(`/search?${qs}`, { signal });
  },
  facets: () => req<Facets>("/facets"),
  status: () => req<Status>("/status"),
  peaks: (id: number, signal?: AbortSignal) => req<{ duration: number; peaks: number[] }>(`/file/${id}/peaks`, { signal }),
  dragPath: (id: number) => req<{ path: string }>(`/file/${id}/drag`),
  exportRegion: (file_id: number, start: number, end: number) =>
    req<{ path: string }>("/export-region", json("POST", { file_id, start, end })),
  reveal: (id: number) => req(`/file/${id}/reveal`, json("POST")),
  similar: (id: number, commercial_only: boolean) =>
    req<SearchResult>(`/similar?file_id=${id}&limit=200${commercial_only ? "&commercial_only=true" : ""}`),
  similarRegion: (file_id: number, start: number, end: number, commercial_only: boolean) =>
    req<SearchResult>("/similar-region", json("POST", { file_id, start, end, commercial_only, limit: 200 })),
  setInCollection: (collection: number, file: number, on: boolean) =>
    req(`/collections/${collection}/files/${file}`, json(on ? "PUT" : "DELETE")),
  createCollection: (name: string) => req<Collection>("/collections", json("POST", { name })),
  deleteCollection: (id: number) => req(`/collections/${id}`, json("DELETE")),
  patchSource: (id: number, patch: Record<string, unknown>) => req(`/sources/${id}`, json("PATCH", patch)),
  renameCollection: (id: number, name: string) => req(`/collections/${id}`, json("PATCH", { name })),
  markCollectionUsed: (id: number) => req<{ changed: number; project: string }>(`/collections/${id}/mark-used`, json("POST")),
  editMetadata: (ids: number[], fields: Record<string, string>) => req<{ updated: number }>("/metadata", json("PATCH", { ids, fields })),
  writeBack: (ids: number[]) =>
    req<{ results: { id: number; name: string; status: string; detail?: string }[] }>("/write-back", json("POST", { ids })),
  setUsage: (ids: number[], project: string, used = true) => req<{ changed: number }>("/usage", json("POST", { ids, project, used })),
  exportAudit: (project: string | null) => req<{ path: string }>("/audit/export", json("POST", { project })),
  addRoot: (path: string) => req<{ id: number }>("/roots", json("POST", { path })),
  scan: () => req("/scan", json("POST")),
  audioUrl: (id: number) => `${API}/file/${id}/audio`,
};
