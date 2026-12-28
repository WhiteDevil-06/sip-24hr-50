import { defineConfig } from "@playwright/test";

const frontend = "http://127.0.0.1:3137";
const api = "http://127.0.0.1:8137";
const python = process.env.SOILCAST_PYTHON ??
  (process.platform === "win32" ? "../.venv/Scripts/python.exe" : "../.venv/bin/python");

export default defineConfig({
  testDir: "tests",
  outputDir: "../tmp/playwright-results",
  workers: 1,
  timeout: 90000,
  expect: { timeout: 20000 },
  use: { baseURL: frontend, trace: "retain-on-failure" },
  webServer: [
    {
      command: '"' + python + '" -B ../backend/run.py --port 8137',
      url: api + "/health",
      env: { SOILCAST_ORIGINS: frontend, PYTHONUTF8: "1", OMP_NUM_THREADS: "2" },
      timeout: 180000,
    },
    {
      command: "node node_modules/next/dist/bin/next dev -H 127.0.0.1 -p 3137",
      url: frontend,
      env: { NEXT_PUBLIC_API_BASE_URL: api, NEXT_TELEMETRY_DISABLED: "1" },
      timeout: 180000,
    },
  ],
});
