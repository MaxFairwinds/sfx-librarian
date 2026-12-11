// What differs between macOS, Windows and Linux in the window itself.
const ua = navigator.userAgent;
export const isMac = /Mac/i.test(ua);
export const isWindows = /Windows/i.test(ua);
export const isLinux = !isMac && !isWindows;
/** What the file manager is called here. */
export const fileManager = isMac ? "Finder" : isWindows ? "Explorer" : "file manager";
/** The last part of a path, whichever way its slashes lean. */
export const baseName = (path: string) => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? path;
/** The key that adds one row to a selection: Command on a Mac, Ctrl elsewhere. */
export const addKey = (e: MouseEvent | KeyboardEvent) => (isMac ? e.metaKey : e.ctrlKey);
