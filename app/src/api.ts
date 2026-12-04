// The backend serves the built UI itself on its own port; from Vite or the Tauri shell we call it cross-origin.
export const API = location.port === "47810" ? "" : "http://127.0.0.1:47810";

export interface Row {
  id: number; path: string; name: string; ext: string;
  duration: number | null; sample_rate: number | null; bit_depth: number | null; channels: number | null;
  cat_id: string | null; category: string | null; subcategory: string | null; fx_name: string | null;
  description: string | null; keywords: string | null; creator: string | null;
  source_id: number | null; library: string | null; commercial_use: number | null;
  fav: number; used: number; error: string | null;
}
export interface SearchResult { total: number; mode: "browse" | "all" | "any" | "error"; results: Row[] }
export interface Library {
  id: number; name: string; vendor: string | null; license_type: string | null;
  commercial_use: number | null; access_ends: string | null; notes: string | null; n: number;
}
export interface Collection { id: number; name: string; n: number }
export interface Facets {
  categories: { name: string; n: number }[]; libraries: Library[];
  sample_rates: { v: number; n: number }[]; collections: Collection[];
}
export interface Status {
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
  similar: (id: number) => req<SearchResult>(`/similar?file_id=${id}`),
  setInCollection: (collection: number, file: number, on: boolean) =>
    req(`/collections/${collection}/files/${file}`, json(on ? "PUT" : "DELETE")),
  createCollection: (name: string) => req<Collection>("/collections", json("POST", { name })),
  deleteCollection: (id: number) => req(`/collections/${id}`, json("DELETE")),
  patchSource: (id: number, patch: Record<string, unknown>) => req(`/sources/${id}`, json("PATCH", patch)),
  addRoot: (path: string) => req<{ id: number }>("/roots", json("POST", { path })),
  scan: () => req("/scan", json("POST")),
  audioUrl: (id: number) => `${API}/file/${id}/audio`,
};
