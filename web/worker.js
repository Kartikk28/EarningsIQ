// Runs the Python engine off the main thread, so the page never freezes.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const ready = (async () => {
  const py = await loadPyodide();
  await py.loadPackage("numpy");
  const bundle = await fetch("engine.zip");
  if (!bundle.ok) throw new Error(`engine.zip: ${bundle.status}`);
  py.unpackArchive(await bundle.arrayBuffer(), "zip", { extractDir: "/engine" });
  py.runPython("import sys; sys.path.insert(0, '/engine')");
  return py.pyimport("bridge");
})();

ready.then(
  () => postMessage({ ready: true }),
  (error) => postMessage({ ready: false, error: String(error) }),
);

onmessage = async ({ data: { id, name, payload } }) => {
  try {
    const bridge = await ready;
    postMessage({ id, result: JSON.parse(bridge[name](JSON.stringify(payload))) });
  } catch (error) {
    // Python errors arrive as a traceback; the last line is the message.
    const message = String(error.message ?? error).trim().split("\n").pop().replace(/^[\w.]+: /, "");
    postMessage({ id, error: message });
  }
};
