// Runs the network away from the page, so that dragging stays smooth.
import * as ort from "./ort/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;

let session;

async function load({ url, bytes, size }) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} for ${url}`);
  const model = new Uint8Array(bytes);
  let done = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { value, done: end } = await reader.read();
    if (end) break;
    model.set(value, done);
    done += value.length;
    postMessage({ type: "progress", done: done / bytes });
  }
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  await run({ pixels: new Float32Array(3 * size * size), size }); // the first run is slower
  postMessage({ type: "ready" });
}

async function run({ pixels, size }) {
  const output = await session.run({ pixels: new ort.Tensor("float32", pixels, [1, 3, size, size]) });
  return { scores: output.scores.data, evidence: output.evidence.data, side: output.evidence.dims[3] };
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else postMessage({ type: "result", id: data.id, ...(await run(data)) });
  } catch (error) {
    postMessage({ type: "error", message: String(error?.message ?? error) });
  }
};
