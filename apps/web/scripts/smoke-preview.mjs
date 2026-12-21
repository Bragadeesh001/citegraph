import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const previewUrl = "http://127.0.0.1:4173/";
const viteBin = fileURLToPath(new URL("../node_modules/vite/bin/vite.js", import.meta.url));
const server = spawn(
  process.execPath,
  [viteBin, "preview", "--host", "127.0.0.1", "--port", "4173", "--strictPort"],
  { stdio: "ignore" },
);

async function verifyPreview() {
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (server.exitCode !== null) {
      throw new Error(`vite preview exited early with code ${server.exitCode}`);
    }
    try {
      const response = await fetch(previewUrl);
      if (response.ok) {
        const html = await response.text();
        if (!html.includes('<div id="root">')) {
          throw new Error("Built index.html is missing the root mount element");
        }
        return;
      }
    } catch {
      // Server is still binding; retry until deadline.
    }
    await delay(250);
  }
  throw new Error(`Timed out waiting for ${previewUrl}`);
}

try {
  await verifyPreview();
} finally {
  server.kill();
  server.unref();
}
