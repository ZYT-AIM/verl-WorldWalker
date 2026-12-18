// Copyright 2026 The verl contributors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const navRoot = process.env.NAV_AGENT_NAV_ROOT;
if (!navRoot) throw new Error('NAV_AGENT_NAV_ROOT is required');
const source = relative => pathToFileURL(path.join(navRoot, relative)).href;
const { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } =
  await import(source('third_party/pi-agent/packages/coding-agent/dist/index.js'));
const toolSetting = process.env.VLN_BATCH_TOOL_SETTING || 'single-view';
if (!['single-view', 'three-view', 'four-view'].includes(toolSetting)) {
  throw new Error('Unsupported WorldWalker view setting');
}
const { default: registerViewTools } = await import(source(`configs/pi/${toolSetting}/tools.ts`));
const { default: registerWorldWalkerSystemPrompt, customizeDefaultPiPrompt } =
  await import(source('configs/pi/WorldWalker/extensions/worldwalker-system-prompt.ts'));
const { default: projectModels } = await import(source('configs/pi/project-models.ts'));
const { createIsolatedTools, logicalWorkspace } = await import(source('src/worldwalker_harness/evaluation/isolated_tools.mjs'));
const { installToolBudget } = await import(source('src/worldwalker_harness/evaluation/tool_budget.mjs'));
const { modelHttpSettings } = await import(source('src/worldwalker_harness/evaluation/model_http_timeout.mjs'));
const { requireThinkingLevel } = await import(source('src/worldwalker_harness/evaluation/model_thinking.mjs'));

const cwd = process.cwd();
const runtime = path.join(cwd, '.runtime');
fs.mkdirSync(runtime, { recursive: true });
const controller = process.env.PI_VLN_URL;
const modelUrl = process.env.VLN_BATCH_MODEL_URL;
const modelId = process.env.VLN_BATCH_MODEL_ID;
const contextWindow = Number(process.env.NAV_AGENT_CONTEXT_WINDOW || 131072);
const maxTokens = Number(process.env.NAV_AGENT_MAX_TOKENS || 16384);
const maxToolCalls = Number(process.env.VLN_BATCH_MAX_TOOL_CALLS ?? 100);
if (!Number.isSafeInteger(maxToolCalls) || maxToolCalls < 1) {
  throw new Error('VLN_BATCH_MAX_TOOL_CALLS must be a positive integer');
}
if (!controller || !modelUrl || !modelId || !Number.isInteger(contextWindow) || !Number.isInteger(maxTokens) ||
    contextWindow < 1 || contextWindow > 131072 || maxTokens < 1 || maxTokens > 16384 || maxTokens > contextWindow) {
  throw new Error('Explicit model/controller URLs and valid training context limits are required');
}
const agentsContent = fs.readFileSync(path.join(cwd, 'AGENTS.md'), 'utf8');
fs.writeFileSync(path.join(runtime, 'AGENTS.loaded.md'), agentsContent);
const projectSettings = modelHttpSettings('sglang-local', modelId,
  JSON.parse(fs.readFileSync(path.join(cwd, '.pi/settings.json'), 'utf8')));
const settingsManager = SettingsManager.inMemory({ ...projectSettings,
  compaction: { ...projectSettings.compaction, enabled: false },
  packages: [], extensions: [], skills: [], prompts: [], themes: [] });
const rawFetch = globalThis.fetch;
globalThis.fetch = (input, options = {}) => {
  const url = typeof input === 'string' || input instanceof URL ? String(input) : input.url;
  if (new URL(url).origin === new URL(controller).origin) {
    const headers = new Headers(options.headers);
    headers.set('X-VLN-Batch-Token', process.env.VLN_BATCH_TOKEN);
    options = { ...options, headers };
  }
  return rawFetch(input, options);
};

let sandbox;
let session;
let sessionManager;
let budget;
let turns = 0;
let retries = 0;
let lastStopReason = null;
let termination = 'error';
let error = null;
try {
  fs.mkdirSync(path.join(runtime, 'tmp'), { recursive: true });
  process.env.TMPDIR = path.join(runtime, 'tmp');
  sandbox = await createIsolatedTools(cwd);
  fs.writeFileSync(path.join(runtime, 'isolation.json'), JSON.stringify(sandbox.receipt));
  const modelRuntime = await ModelRuntime.create({ authPath: path.join(runtime, 'auth.json'),
    modelsPath: null, modelsStorePath: path.join(runtime, 'models-store'), refreshOnCreate: false });
  const registerModels = pi => projectModels({ ...pi, registerProvider(name, config) {
    pi.registerProvider(name, name === 'sglang-local' ? { ...config,
      models: config.models.map(model => model.id === modelId ? { ...model,
        baseUrl: modelUrl, contextWindow, maxTokens } : model),
    } : config);
  } });
  registerModels({ registerProvider: (name, config) => modelRuntime.registerProvider(name, config) });
  const isolatedVln = pi => registerViewTools(pi, {
    cwd: logicalWorkspace, filesystem: sandbox.filesystem, enableMap: false,
  });
  const loader = new DefaultResourceLoader({ cwd, agentDir: runtime, settingsManager,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    agentsFilesOverride: () => ({ agentsFiles: [{ path: path.join(logicalWorkspace, 'AGENTS.md'), content: agentsContent }] }),
    skillsOverride: base => ({ ...base, skills: base.skills.map(skill => ({ ...skill, promptPath: path.relative(cwd, skill.filePath) })) }),
    additionalSkillPaths: [path.join(cwd, '.pi/skills/vln-visual-reference')],
    extensionFactories: [isolatedVln, registerModels, registerWorldWalkerSystemPrompt] });
  await loader.reload();
  if (loader.getSkills().skills.map(skill => skill.name).join(',') !== 'vln-visual-reference') {
    throw new Error(toolSetting + ' must load the visual reference skill');
  }
  const selectedModel = modelRuntime.getModel('sglang-local', modelId);
  requireThinkingLevel(selectedModel, 'medium');
  sessionManager = SessionManager.create(cwd, path.join(runtime, 'sessions'));
  ({ session } = await createAgentSession({ cwd: logicalWorkspace, agentDir: runtime,
    settingsManager, modelRuntime, model: selectedModel, thinkingLevel: 'medium',
    resourceLoader: loader, sessionManager, customTools: sandbox.customTools }));
  const activeTools = session.getActiveToolNames();
  const expected = ['read', 'bash', 'edit', 'write', 'vln_observe', 'vln_move'];
  if (activeTools.length !== expected.length || expected.some(name => !activeTools.includes(name))) {
    throw new Error('Training tool registration differs from the evaluation: ' + JSON.stringify(activeTools));
  }
  fs.writeFileSync(path.join(runtime, 'system-prompt.txt'),
    customizeDefaultPiPrompt(session.systemPrompt, loader.getSystemPrompt()));
  fs.writeFileSync(path.join(runtime, 'tool-registration.json'), JSON.stringify({
    toolSetting, activeTools, isolation: 'workspace-public-https-v3',
    thinkingLevel: session.thinkingLevel, contextWindow, maxTokens, maxToolCalls, compaction: settingsManager.getCompactionSettings(),
  }));
  if (settingsManager.getCompactionSettings().enabled) throw new Error('Training compaction must be disabled');
  budget = installToolBudget(session, maxToolCalls);
  session.subscribe(event => {
    if (event.type === 'auto_retry_start') retries++;
    if (['message_end', 'tool_execution_end', 'auto_retry_start', 'auto_retry_end'].includes(event.type)) {
      process.stdout.write(JSON.stringify(event) + '\n');
    }
    if (event.type === 'turn_end') turns++;
    if (event.type === 'message_end' && event.message.role === 'assistant') lastStopReason = event.message.stopReason;
  });
  try {
    await session.prompt(process.env.VLN_BATCH_INSTRUCTION);
  } catch (failure) {
    if (!budget.reached) throw failure;
  }
  termination = budget.reached ? 'tool_limit' : lastStopReason === 'stop' ? 'normal' : (lastStopReason || 'incomplete');
} catch (failure) {
  error = { type: failure.name, message: failure.message, stack: failure.stack };
  console.error(JSON.stringify(error));
  process.exitCode = 1;
} finally {
  fs.writeFileSync(path.join(runtime, 'agent-result.json'), JSON.stringify({ termination, lastStopReason,
    toolCalls: budget?.calls || 0, maxToolCalls, turns, retries, toolSetting, error,
    session: sessionManager?.getSessionFile() || null }));
  session?.dispose();
  if (sandbox) await sandbox.dispose();
}
