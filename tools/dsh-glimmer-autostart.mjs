/**
 * DeepSeek Harness Cordis plugin: auto-starts local glimmer.exe in lazy mode
 * (0 MiB VRAM until first request, automatic idle VRAM unload, and 256K/512K
 * context auto-switching) when DeepSeek Harness boots, and cleanly stops the
 * spawned child when DeepSeek Harness exits.
 *
 * If a glimmer server is already listening on the configured port (e.g. started
 * manually via serve-glimmer-*.bat), this plugin reuses it and leaves it alone
 * on exit.
 */

import { spawn } from 'node:child_process'
import fs from 'node:fs'
import net from 'node:net'
import path from 'node:path'

export const name = 'glimmer-autostart'

function isPortOpen(host, port, timeoutMs = 400) {
  return new Promise((resolve) => {
    const connectHost = host === '0.0.0.0' || host === '::' ? '127.0.0.1' : host
    const sock = net.createConnection({ host: connectHost, port })
    let settled = false
    const done = (open) => {
      if (settled) return
      settled = true
      sock.destroy()
      resolve(open)
    }
    sock.setTimeout(timeoutMs, () => done(false))
    sock.once('connect', () => done(true))
    sock.once('error', () => done(false))
  })
}

export function apply(ctx, rawConfig = {}) {
  const cfg = {
    glimmerExe: 'D:/glimmer/build/glimmer.exe',
    modelPath: 'D:/glimmer/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
    draftPath: 'D:/glimmer/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
    mmprojPath: 'D:/glimmer/models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf',
    host: '127.0.0.1',
    port: 4860,
    ctx: 262144,
    kv: 'fp16',
    ramCacheGb: 16,
    alias: 'Muse-Glimmer-1.5-30B',
    idleUnloadSec: 300,
    lazy: true,
    autoCtx: true,
    ...rawConfig,
  }

  const logInfo = (msg) => {
    try {
      ctx.logger?.info?.(`[glimmer-autostart] ${msg}`)
    } catch {}
  }
  const logWarn = (msg) => {
    try {
      ctx.logger?.warn?.(`[glimmer-autostart] ${msg}`)
    } catch {}
  }

  let child = null
  let disposed = false
  let restartTimer = null
  let recentExits = []

  const killChild = () => {
    if (restartTimer) {
      clearTimeout(restartTimer)
      restartTimer = null
    }
    const proc = child
    child = null
    if (!proc || proc.exitCode !== null || proc.killed) return
    try {
      proc.kill()
    } catch {}
  }

  const onProcessExit = () => killChild()
  process.once('exit', onProcessExit)

  const shutdown = () => {
    if (disposed) return
    disposed = true
    process.off('exit', onProcessExit)
    killChild()
  }

  const spawnServer = () => {
    if (disposed) return
    if (!fs.existsSync(cfg.glimmerExe)) {
      logWarn(`glimmer binary not found at ${cfg.glimmerExe}; skipping autostart`)
      return
    }
    if (!fs.existsSync(cfg.modelPath)) {
      logWarn(`glimmer model not found at ${cfg.modelPath}; skipping autostart`)
      return
    }

    const args = [
      'serve',
      '-m', cfg.modelPath,
    ]
    if (cfg.draftPath && fs.existsSync(cfg.draftPath)) {
      args.push('-md', cfg.draftPath)
    }
    if (cfg.mmprojPath && fs.existsSync(cfg.mmprojPath)) {
      args.push('--mmproj', cfg.mmprojPath)
    }
    args.push(
      '--ctx', String(cfg.ctx),
      '--kv', String(cfg.kv),
      '--ram-cache-gb', String(cfg.ramCacheGb),
      '--host', String(cfg.host),
      '--port', String(cfg.port),
      '--alias', String(cfg.alias),
    )
    if (cfg.lazy) args.push('--lazy')
    if (cfg.autoCtx) args.push('--auto-ctx')
    if (cfg.idleUnloadSec > 0) args.push('--idle-unload', String(cfg.idleUnloadSec))

    logInfo(`starting glimmer on ${cfg.host}:${cfg.port} (lazy=${cfg.lazy}, idleUnload=${cfg.idleUnloadSec}s)`)
    const proc = spawn(cfg.glimmerExe, args, {
      cwd: path.dirname(path.dirname(cfg.glimmerExe)),
      windowsHide: true,
      stdio: ['ignore', 'ignore', 'pipe'],
    })
    child = proc

    let stderrBuf = ''
    proc.stderr?.setEncoding('utf8')
    proc.stderr?.on('data', (chunk) => {
      stderrBuf += chunk
      let nl
      while ((nl = stderrBuf.indexOf('\n')) !== -1) {
        const line = stderrBuf.slice(0, nl).trim()
        stderrBuf = stderrBuf.slice(nl + 1)
        if (line.length > 0) logInfo(line)
      }
    })
    proc.stderr?.unref?.()
    proc.unref?.()

    proc.once('error', (err) => {
      logWarn(`failed to spawn glimmer: ${err?.message ?? err}`)
      if (child === proc) child = null
    })

    proc.once('exit', (code, signal) => {
      if (child === proc) child = null
      if (disposed) return
      logWarn(`glimmer exited unexpectedly (code=${code}, signal=${signal})`)
      const now = Date.now()
      recentExits = recentExits.filter((t) => now - t < 60_000)
      recentExits.push(now)
      if (recentExits.length > 3) {
        logWarn('glimmer crashed repeatedly within 60s; disabling autostart retry')
        return
      }
      restartTimer = setTimeout(async () => {
        restartTimer = null
        if (disposed) return
        if (await isPortOpen(cfg.host, cfg.port)) return
        spawnServer()
      }, 2000)
      restartTimer.unref?.()
    })
  }

  ctx.effect(() => {
    void (async () => {
      if (await isPortOpen(cfg.host, cfg.port)) {
        logInfo(`glimmer already listening on ${cfg.host}:${cfg.port}; reusing existing server`)
        return
      }
      spawnServer()
    })()
    return shutdown
  })
}
