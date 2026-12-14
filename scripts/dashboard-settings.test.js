// Exercise the standalone dashboard offline, without the experiment server.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = readFileSync(
  join(__dirname, "../assignments/assignment3-scaling/examples/dashboard.html"),
  "utf8",
);
const script = html.split("<script>")[1].split("</script>")[0];

function loadDashboard(storage) {
  const fields = new Map();
  function field(id) {
    if (!fields.has(id)) fields.set(id, new EventTarget());
    return fields.get(id);
  }
  const document = new EventTarget();
  document.getElementById = field;
  const localStorage = {
    getItem: key => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, String(value)),
    removeItem: key => storage.delete(key),
  };
  const context = vm.createContext({ document, localStorage });
  vm.runInContext(script, context);
  // Isolate connection settings from notifications, timers and network I/O.
  vm.runInContext("toast = refresh = () => {};", context);
  document.dispatchEvent(new Event("DOMContentLoaded"));
  return { field, state: vm.runInContext("state", context) };
}

test("connection details last one page load and display preferences survive", () => {
  const storage = new Map([
    ["expdash.autoRefresh", "0"],
    ["expdash.apiUrl", "https://previous.invalid"],
    ["expdash.apiKey", "obsolete"],
  ]);
  const { field, state } = loadDashboard(storage);
  const defaultUrl = state.apiUrl;
  assert.notEqual(defaultUrl, "https://previous.invalid");
  assert.equal(field("apiKey").value, "");
  field("apiUrl").value = "https://example.invalid";
  field("apiKey").value = "testonly";
  field("saveSettingsBtn").dispatchEvent(new Event("click"));
  assert.equal(state.apiUrl, "https://example.invalid");
  assert.equal(state.apiKey, "testonly");
  assert.deepEqual([...storage], [["expdash.autoRefresh", "0"]]);

  const next = loadDashboard(storage);
  assert.equal(next.state.apiUrl, defaultUrl);
  assert.equal(next.state.apiKey, "");
  assert.equal(next.field("autoRefresh").checked, false);
});
