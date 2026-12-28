import { expect, test, type Page } from "@playwright/test";

async function openSimulation(page: Page) {
  await page.goto("/");
  await page.getByRole("button", { name: /Open Simulation/ }).click();
}

const run = (page: Page) => page.getByRole("button", { name: "RUN PREDICTION" }).click();
const results = (page: Page) => page.getByRole("region", { name: "Prediction results", exact: true });

test("real scalar and trajectory endpoints, benchmark values and failed replacement", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  const records = page.waitForResponse("**/api/v1/research-benchmarks");
  await openSimulation(page);
  const scalar = page.waitForResponse("**/api/v1/predict/compare-models");
  const path = page.waitForResponse("**/api/v1/predict/trajectory");
  await run(page);
  const comparison = await (await scalar).json();
  const trajectory = await (await path).json();
  const point = comparison.models[0].predicted_sm_50cm.toFixed(2);
  const end = trajectory.window_analysis.end_predicted_sm.toFixed(2);
  await expect(results(page)).toContainText(point + "% VWC");
  await expect(page.getByRole("region", { name: "Irrigation decision" })).toContainText(
    "trajectory endpoint of " + end + "% VWC",
  );
  await page.getByLabel("Select historical episode").selectOption("HIST-002-MONSOON");
  await page.route("**/api/v1/predict/trajectory", route => route.fulfill({ status: 503 }));
  await run(page);
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Prediction Error");
  await expect(results(page)).toHaveCount(0);
  await page.getByRole("button", { name: "Model Comparison", exact: true }).click();
  const rmse = (await (await records).json()).phase1_model_comparison.models.gru.test_metrics.rmse;
  await expect(page.getByText(/Slightly higher overall/)).toContainText(rmse.toFixed(4));
  expect(errors).toEqual([]);
});

test("outdated episode response cannot replace the newest selection", async ({ page }) => {
  await openSimulation(page);
  let release!: () => void;
  const waiting = new Promise<void>(resolve => { release = resolve; });
  const delayed = page.waitForRequest("**/historical-samples/HIST-001-DROUGHT");
  await page.route("**/historical-samples/HIST-001-DROUGHT", async route => {
    await waiting;
    await route.continue();
  });
  await run(page);
  await delayed;
  await page.getByLabel("Select historical episode").selectOption("HIST-002-MONSOON");
  await run(page);
  await expect(results(page)).toContainText("HIST-002-MONSOON");
  const old = page.waitForResponse("**/historical-samples/HIST-001-DROUGHT");
  release();
  await (await old).finished();
  await expect(results(page)).toContainText("HIST-002-MONSOON");
  await expect(results(page)).not.toContainText("HIST-001-DROUGHT");
});

test("degraded startup, empty catalog and recovery", async ({ page }) => {
  await page.route("**/api/health", route => route.fulfill({ json: { status: "degraded", model_loaded: false } }));
  await page.goto("/");
  await expect(page.getByRole("main").getByRole("alert")).toContainText("unavailable");
  await page.unroute("**/api/health");
  await page.route("**/api/v1/historical-samples", route => route.fulfill({ json: [] }));
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("No historical episodes");
  await page.unroute("**/api/v1/historical-samples");
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("button", { name: /Open Simulation/ })).toBeVisible();
});

test("mobile simulation, keyboard controls and all model families", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openSimulation(page);
  for (const model of ["GRU", "XGBoost", "Persistence"]) {
    await page.getByRole("button", { name: model, exact: true }).press("Enter");
    await run(page);
    await expect(results(page)).toContainText(model);
  }
  await page.getByRole("tab", { name: /48/ }).click();
  await expect(results(page)).toContainText("+48 hours");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("profile changes invalidate predictions and block incompatible inputs", async ({ page }) => {
  await openSimulation(page);
  await run(page);
  await expect(results(page)).toBeVisible();
  await page.getByRole("button", { name: "Data & Configuration", exact: true }).click();
  await page.locator("#cfg-select").selectOption("shallow-30cm-hourly");
  await expect(page.getByText("Incompatible Profile", { exact: true }).first()).toBeVisible();
  await page.getByRole("button", { name: "Dashboard", exact: true }).click();
  await page.getByRole("button", { name: /Open Simulation/ }).click();
  await expect(page.getByRole("button", { name: "RUN PREDICTION" })).toBeDisabled();
  await expect(results(page)).toHaveCount(0);
  await page.getByRole("button", { name: /Fix in Data/ }).click();
  await page.locator("#cfg-select").selectOption("iisc-berambadi-5feat-15min");
  await expect(page.getByText("Compatible Profile", { exact: true })).toBeVisible();
});
