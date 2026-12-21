import { defineConfig, devices } from "@playwright/test";

const isCi = Boolean(process.env.CI);

export default defineConfig({
  testDir: "./e2e",
  testIgnore: ["**/blueprints/**"],
  fullyParallel: false,
  retries: isCi ? 1 : 0,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "on-first-retry",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: [
    {
      command: "uv run --project ../api citegraph serve",
      url: "http://127.0.0.1:8000/health",
      reuseExistingServer: !isCi,
      timeout: 30_000,
    },
    {
      command: "pnpm preview",
      url: "http://127.0.0.1:5173",
      reuseExistingServer: !isCi,
      timeout: 30_000,
    },
  ],
});
