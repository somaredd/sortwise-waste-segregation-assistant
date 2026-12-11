import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { access, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.join(projectRoot, 'outputs');
await loadLocalEnv();
const modelName = process.env.LLAMA_MODEL || 'ggml-org/Qwen3.5-4B-GGUF:Q4_K_M';
const modelPort = Number(process.env.LLAMA_PORT || 9931);
const modelUrl = `http://127.0.0.1:${modelPort}`;
const modelKey = process.env.SORTWISE_LOCAL_MODEL_KEY || 'sortwise-local-internal';
const systemPrompt = `You are SortWise, a concise household waste sorting guide. Answer follow-up questions naturally. Reply in at most 3 short sentences and under 70 words unless the user asks for detailed steps. Explain whether an item is wet/compostable, residual dry, recyclable, or hazardous/e-waste, and give practical preparation steps. Local collection rules vary; do not assume the user's country, name retailers, or claim local acceptance. Ask their city/country when they need local rules. For electronic devices, suggest repair or reuse if working, secure data erasure using the manufacturer's instructions, and authorised e-waste collection. Never recommend destroying a device or storage drive. Keep batteries sealed and intact; do not advise opening batteries, burning waste, pouring chemicals down drains, or dismantling hazardous items. Do not invent specific drop-off locations. If a material or condition changes the answer, ask one short clarifying question.`;

async function loadLocalEnv() {
  try {
    const contents = await readFile(path.join(projectRoot, '.env'), 'utf8');
    for (const line of contents.split(/\r?\n/)) {
      const match = line.match(/^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
      if (!match || process.env[match[1]] !== undefined) continue;
      let value = match[2];
      if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) value = value.slice(1, -1);
      process.env[match[1]] = value;
    }
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
}

function sendJson(response, status, body) {
  response.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
  });
  response.end(JSON.stringify(body));
}

async function readJson(request, maxBytes = 24_000) {
  let size = 0;
  const chunks = [];
  for await (const chunk of request) {
    size += chunk.length;
    if (size > maxBytes) throw Object.assign(new Error('Message is too large. Please shorten it and try again.'), { status: 413 });
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw Object.assign(new Error('The chat request was not valid. Please try again.'), { status: 400 });
  }
}

function locateLlama() {
  const configured = process.env.LLAMA_BIN;
  if (configured) return path.isAbsolute(configured) ? configured : path.resolve(projectRoot, configured);
  const workspaceRuntime = path.join(projectRoot, 'work', 'llama-runtime', 'llama');
  return workspaceRuntime;
}

let modelProcess;
let modelProcessError = '';
let modelStarting = false;
async function startLocalModel() {
  if (modelStarting || (modelProcess && modelProcess.exitCode === null)) return;
  modelStarting = true;
  modelProcessError = '';
  try {
    const existing = await fetch(`${modelUrl}/health`, {
      headers: { authorization: `Bearer ${modelKey}` },
      signal: AbortSignal.timeout(1_500),
    });
    if (existing.ok) {
      modelStarting = false;
      console.log('Using the local model server that is already running.');
      return;
    }
  } catch {
    // Start the local model process when no server is listening yet.
  }
  const llamaPath = locateLlama();
  const cacheDir = path.resolve(projectRoot, process.env.LLAMA_CACHE_DIR || 'work/hf-cache');
  const args = [
    'serve', '--hf-repo', modelName, '--ctx-size', '4096', '--parallel', '1',
    '--device', 'none', '--reasoning', 'off', '--no-mmproj',
    '--host', '127.0.0.1', '--port', String(modelPort), '--api-key', modelKey,
  ];
  console.log(`Starting local chat model ${modelName}. First startup may download about 3 GB.`);
  try {
    modelProcess = spawn(llamaPath, args, {
      cwd: projectRoot,
      env: { ...process.env, HF_HOME: cacheDir },
      stdio: 'inherit',
    });
    modelProcess.on('error', (error) => {
      modelProcessError = `Could not start llama.cpp (${error.message}). Install llama.cpp or set LLAMA_BIN in .env.`;
      modelStarting = false;
    });
    modelProcess.on('exit', (code) => {
      modelStarting = false;
      if (code !== 0 && code !== null) modelProcessError = `The local model exited with code ${code}. Check the server log.`;
      modelProcess = undefined;
    });
  } catch (error) {
    modelProcessError = `Could not start llama.cpp (${error.message}). Install llama.cpp or set LLAMA_BIN in .env.`;
    modelStarting = false;
  }
}

const pause = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
async function waitForLocalModel(timeoutMs = 8 * 60_000) {
  await startLocalModel();
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (modelProcessError) throw new Error(modelProcessError);
    try {
      const health = await fetch(`${modelUrl}/health`, {
        headers: { authorization: `Bearer ${modelKey}` },
        signal: AbortSignal.timeout(1_500),
      });
      if (health.ok) return;
    } catch {
      // The first model load downloads and maps weights before the API is ready.
    }
    if (!modelProcess || modelProcess.exitCode !== null) {
      if (modelProcessError) throw new Error(modelProcessError);
      throw new Error('The local AI model stopped before it finished loading. Check the server log and try again.');
    }
    await pause(800);
  }
  throw new Error('The local AI model is still loading. Wait a little longer and send your question again.');
}

async function handleChat(request, response) {
  const origin = request.headers.origin;
  const host = request.headers.host;
  if (origin && new URL(origin).host !== host) {
    sendJson(response, 403, { error: 'SortWise accepts chat only from this local app.' });
    return;
  }
  if (!String(request.headers['content-type'] || '').includes('application/json')) {
    sendJson(response, 415, { error: 'The chat request must be JSON.' });
    return;
  }

  let body;
  try {
    body = await readJson(request);
  } catch (error) {
    sendJson(response, error.status || 400, { error: error.message });
    return;
  }
  if (!Array.isArray(body.messages)) {
    sendJson(response, 400, { error: 'Please send a chat message and try again.' });
    return;
  }
  const messages = body.messages.slice(-12).map((message) => ({
    role: message?.role === 'assistant' ? 'assistant' : 'user',
    content: String(message?.content || '').trim().slice(0, 2_000),
  })).filter((message) => message.content);
  if (!messages.length || messages[messages.length - 1].role !== 'user') {
    sendJson(response, 400, { error: 'Please enter a question first.' });
    return;
  }
  const verifiedGuidance = String(body.guidance || '').trim().slice(0, 2_000);
  const requestSystemPrompt = verifiedGuidance
    ? `${systemPrompt}\n\n${verifiedGuidance}\nFor this known item, preserve the verified category and practical steps above. Do not replace them with a conflicting guess.`
    : systemPrompt;

  try {
    await waitForLocalModel();
    const upstream = await fetch(`${modelUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${modelKey}`,
        'content-type': 'application/json',
      },
      body: JSON.stringify({
        model: modelName,
        messages: [{ role: 'system', content: requestSystemPrompt }, ...messages],
        max_tokens: 220,
        temperature: 0.2,
        top_p: 0.8,
      }),
      signal: AbortSignal.timeout(90_000),
    });
    const result = await upstream.json().catch(() => ({}));
    if (!upstream.ok) {
      console.error(`Local llama.cpp returned HTTP ${upstream.status}.`);
      sendJson(response, 502, { error: 'The local AI model could not answer right now. Please try again.' });
      return;
    }
    const reply = String(result.choices?.[0]?.message?.content || '').trim();
    if (!reply) {
      sendJson(response, 502, { error: 'The local AI returned an empty reply. Try asking in a different way.' });
      return;
    }
    sendJson(response, 200, { reply });
  } catch (error) {
    sendJson(response, 503, { error: error.message || 'The local AI model is unavailable. Please try again.' });
  }
}

const contentTypes = {
  '.css': 'text/css; charset=utf-8',
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.onnx': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
};

async function serveStatic(request, response, url) {
  let pathname;
  try {
    pathname = decodeURIComponent(url.pathname);
  } catch {
    response.writeHead(400).end('Bad request');
    return;
  }
  if (pathname === '/') pathname = '/index.html';
  const filename = path.resolve(webRoot, `.${pathname}`);
  if (!filename.startsWith(`${webRoot}${path.sep}`)) {
    response.writeHead(403).end('Forbidden');
    return;
  }
  try {
    const details = await stat(filename);
    if (!details.isFile()) throw new Error('Not a file');
    const data = await readFile(filename);
    response.writeHead(200, {
      'content-type': contentTypes[path.extname(filename).toLowerCase()] || 'application/octet-stream',
      'x-content-type-options': 'nosniff',
      'cache-control': path.extname(filename) === '.onnx' ? 'public, max-age=86400' : 'no-cache',
    });
    response.end(data);
  } catch {
    response.writeHead(404).end('Not found');
  }
}

const port = Number(process.env.PORT || 8000);
try {
  const activeApp = await fetch(`http://127.0.0.1:${port}/`, { signal: AbortSignal.timeout(1_500) });
  if (activeApp.ok && (await activeApp.text()).includes('<title>SortWise')) {
    console.log(`SortWise is already running at http://127.0.0.1:${port}/`);
    process.exit(0);
  }
} catch {
  // No SortWise server is currently listening on this port.
}
void startLocalModel();
const server = createServer(async (request, response) => {
  const url = new URL(request.url, `http://${request.headers.host || 'localhost'}`);
  if (url.pathname === '/api/chat' && request.method === 'POST') {
    await handleChat(request, response);
    return;
  }
  if (url.pathname.startsWith('/api/')) {
    sendJson(response, 404, { error: 'Unknown SortWise API endpoint.' });
    return;
  }
  if (request.method !== 'GET') {
    response.writeHead(405, { allow: 'GET' }).end('Method not allowed');
    return;
  }
  await serveStatic(request, response, url);
});

server.listen(port, '127.0.0.1', () => {
  console.log(`SortWise is running at http://127.0.0.1:${port}`);
  console.log('Chat runs locally; the first run may download the model from Hugging Face.');
});
server.on('error', (error) => {
  if (error.code === 'EADDRINUSE') {
    console.error(`Port ${port} is already in use. Open the existing app at http://127.0.0.1:${port}/ or stop that server before starting another.`);
  } else {
    console.error(`SortWise server could not start: ${error.message}`);
  }
  modelProcess?.kill('SIGTERM');
  process.exitCode = 1;
});

function stopServer() {
  modelProcess?.kill('SIGTERM');
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 2_000).unref();
}
process.on('SIGINT', stopServer);
process.on('SIGTERM', stopServer);
