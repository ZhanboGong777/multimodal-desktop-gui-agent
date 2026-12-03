#!/usr/bin/env node
'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const { pathToFileURL } = require('node:url');

const FIXTURE = path.join(__dirname, 'week7_fixtures.html');
const EDGE_DEFAULT = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const ACTION_KEYS = new Set([
  'Enter', 'Escape', 'Tab', 'Backspace', 'Delete', 'ArrowLeft', 'ArrowRight',
  'ArrowUp', 'ArrowDown', 'Home', 'End',
]);

function integer(value, field, min, max) {
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`${field} must be an integer between ${min} and ${max}`);
  }
  return value;
}

function fixtureName(value, field) {
  if (typeof value !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(value)) {
    throw new Error(`${field} must be a fixture name of 1 to 64 letters, digits, underscores or hyphens`);
  }
  return value;
}

class BrowserBridge {
  constructor(headed = false) {
    this.headless = !headed;
    this.browser = null;
    this.context = null;
    this.page = null;
    this.fixtureURL = null;
  }

  async launch(width, height) {
    const modulePath = process.env.WEEK7_PLAYWRIGHT_PATH ||
      path.resolve(path.dirname(process.execPath), '..', 'node_modules', 'playwright');
    const edgePath = process.env.WEEK7_EDGE_EXECUTABLE || EDGE_DEFAULT;
    if (!path.isAbsolute(modulePath) || !path.isAbsolute(edgePath)) {
      throw new Error('Playwright module and Edge executable paths must be absolute');
    }
    const { chromium } = require(modulePath);
    const options = { executablePath: edgePath, headless: this.headless, timeout: 15000 };
    if (!this.headless) {
      options.args = [`--window-size=${width + 96},${height + 132}`, '--force-device-scale-factor=1'];
    }
    this.browser = await chromium.launch(options);
  }

  async start(request) {
    const width = integer(request.width, 'width', 320, 4096);
    const height = integer(request.height, 'height', 240, 4096);
    const app = fixtureName(request.app, 'app');
    const variant = fixtureName(request.variant, 'variant');
    const fixtureURL = pathToFileURL(FIXTURE);
    fixtureURL.searchParams.set('app', app);
    fixtureURL.searchParams.set('variant', variant);
    const destination = fixtureURL.href;

    await fs.access(FIXTURE);
    const previousSize = this.page?.viewportSize();
    if (!this.headless && previousSize && (previousSize.width !== width || previousSize.height !== height)) {
      await this.close();
    }
    if (!this.browser || !this.browser.isConnected()) {
      await this.launch(width, height);
    }
    if (this.context) {
      await this.context.close();
    }
    this.context = null;
    this.page = null;
    this.fixtureURL = null;

    const context = await this.browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
      offline: true,
      serviceWorkers: 'block',
      acceptDownloads: false,
    });
    try {
      await context.route('**/*', async route => {
        const req = route.request();
        if (req.url() === destination && req.isNavigationRequest() && req.method() === 'GET') {
          await route.continue();
        } else {
          await route.abort('blockedbyclient');
        }
      });
      await context.routeWebSocket('**/*', socket => socket.close({ code: 1008, reason: 'Local fixture only' }));
      const page = await context.newPage();
      context.on('page', popup => { void popup.close().catch(() => {}); });
      page.on('dialog', dialog => { void dialog.dismiss().catch(() => {}); });
      page.setDefaultTimeout(5000);
      await page.goto(destination, { waitUntil: 'load' });
      await page.waitForFunction(() => typeof window.week7Fixture?.snapshot === 'function');
      const actual = await page.evaluate(() => ({
        width: window.innerWidth,
        height: window.innerHeight,
        dpr: window.devicePixelRatio,
      }));
      if (page.url() !== destination || actual.width !== width || actual.height !== height || actual.dpr !== 1) {
        throw new Error('Fixture URL, viewport or pixel ratio does not match the requested setup');
      }
      this.context = context;
      this.page = page;
      this.fixtureURL = destination;
      return { ...actual, version: this.browser.version(), headless: this.headless };
    } catch (error) {
      await context.close();
      throw error;
    }
  }

  activePage() {
    if (!this.page || this.page.isClosed() || this.page.url() !== this.fixtureURL) {
      throw new Error('The local fixture must be started before this operation');
    }
    return this.page;
  }

  point(request) {
    const { width, height } = this.activePage().viewportSize();
    return {
      x: integer(request.x, 'x', 0, width - 1),
      y: integer(request.y, 'y', 0, height - 1),
    };
  }

  async close() {
    if (this.browser) {
      await this.browser.close();
    }
    this.browser = null;
    this.context = null;
    this.page = null;
    this.fixtureURL = null;
  }

  async run(request) {
    if (request.op === 'start') return this.start(request);
    if (request.op === 'quit') {
      await this.close();
      return null;
    }
    const page = this.activePage();
    switch (request.op) {
      case 'capture': {
        const { width, height } = page.viewportSize();
        const png = await page.screenshot({ type: 'png', scale: 'css' });
        return { png_base64: png.toString('base64'), width, height };
      }
      case 'click': {
        if (request.button !== undefined && request.button !== 'left') {
          throw new Error('Only the left mouse button is supported');
        }
        const clicks = integer(request.clicks ?? 1, 'clicks', 1, 2);
        const { x, y } = this.point(request);
        await page.mouse.click(x, y, { button: 'left', clickCount: clicks });
        break;
      }
      case 'type_text':
        if (typeof request.text !== 'string' || Buffer.byteLength(request.text, 'utf8') > 16384) {
          throw new Error('text must be a string of at most 16384 UTF-8 bytes');
        }
        await page.keyboard.insertText(request.text);
        break;
      case 'press':
        if (!ACTION_KEYS.has(request.key)) throw new Error('Unsupported key');
        await page.keyboard.press(request.key);
        break;
      case 'move': {
        const { x, y } = this.point(request);
        await page.mouse.move(x, y);
        break;
      }
      case 'scroll': {
        const { x, y } = this.point(request);
        const amount = integer(request.amount, 'amount', -2000, 2000);
        await page.mouse.move(x, y);
        await page.mouse.wheel(0, amount);
        break;
      }
      case 'snapshot':
        return page.evaluate(() => window.week7Fixture.snapshot());
      default:
        throw new Error('Unknown operation');
    }
    return null;
  }
}

function reply(message) {
  return new Promise((resolve, reject) => {
    process.stdout.write(`${JSON.stringify(message)}\n`, error => error ? reject(error) : resolve());
  });
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length && (args.length !== 1 || args[0] !== '--headed')) {
    throw new Error('Usage: week7_browser_bridge.cjs [--headed]');
  }
  const bridge = new BrowserBridge(args.length === 1);
  const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  try {
    for await (const line of input) {
      let id = null;
      let payload;
      try {
        if (Buffer.byteLength(line, 'utf8') > 131072) throw new Error('Request line exceeds 131072 bytes');
        const request = JSON.parse(line);
        if (!request || typeof request !== 'object' || Array.isArray(request)) throw new Error('Expected an object');
        if (typeof request.id !== 'string' && !Number.isSafeInteger(request.id)) throw new Error('Invalid request id');
        id = request.id;
        payload = { id, ok: true, result: (await bridge.run(request)) ?? null };
        await reply(payload);
        if (request.op === 'quit') break;
      } catch (error) {
        if (payload) throw error;
        await reply({ id, ok: false, error: error.message });
      }
    }
  } finally {
    input.close();
    process.stdin.pause();
    await bridge.close();
  }
}

main().catch(error => {
  process.stderr.write(`${error.message}\n`);
  process.exitCode = 1;
});
