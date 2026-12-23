#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const OUT_FILE = process.env.CNKI_COOKIES_OUT || path.join(ROOT, 'cnki-cookies.json');
const CHROME_DIR =
  process.env.CHROME_USER_DATA ||
  path.join(os.homedir(), 'Library', 'Application Support', 'Google', 'Chrome');
const DB_CANDIDATES = [
  path.join(CHROME_DIR, 'Default', 'Network', 'Cookies'),
  path.join(CHROME_DIR, 'Default', 'Cookies'),
];

function decryptCookie(value, hostKey, key) {
  if (!value.subarray(0, 3).equals(Buffer.from('v10'))) {
    throw new Error(`unsupported cookie encryption prefix "${value.subarray(0, 3).toString('latin1')}"`);
  }
  const decipher = crypto.createDecipheriv('aes-128-cbc', key, Buffer.alloc(16, ' '));
  let plain = Buffer.concat([decipher.update(value.subarray(3)), decipher.final()]);
  const pad = plain[plain.length - 1];
  if (pad >= 1 && pad <= 16) plain = plain.subarray(0, plain.length - pad);
  // Chrome cookie DB v24+ prepends SHA256(host_key) to the decrypted plaintext.
  const hostHash = crypto.createHash('sha256').update(hostKey).digest();
  if (plain.length >= 32 && plain.subarray(0, 32).equals(hostHash)) plain = plain.subarray(32);
  return plain.toString('utf8');
}

function main() {
  const db = DB_CANDIDATES.find((p) => fs.existsSync(p));
  if (!db) throw new Error(`Chrome cookie DB not found under ${CHROME_DIR}`);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnki-cookie-'));
  const tmpDb = path.join(tmpDir, 'Cookies');
  try {
    fs.copyFileSync(db, tmpDb);
    for (const suffix of ['-journal', '-wal', '-shm']) {
      if (fs.existsSync(db + suffix)) fs.copyFileSync(db + suffix, tmpDb + suffix);
    }
    const sql =
      "select host_key,name,path,is_secure,is_httponly,expires_utc,value,hex(encrypted_value) as enc " +
      "from cookies where host_key = 'cnki.net' or host_key like '%.cnki.net';";
    const raw = execFileSync('sqlite3', ['-json', tmpDb, sql], { encoding: 'utf8' });
    const rows = raw.trim() ? JSON.parse(raw) : [];
    if (rows.length === 0) {
      throw new Error('no CNKI cookies found in Chrome profile (log in to CNKI in Chrome first)');
    }
    const password = execFileSync(
      'security',
      ['find-generic-password', '-w', '-s', 'Chrome Safe Storage', '-a', 'Chrome'],
      { encoding: 'utf8' }
    ).replace(/\n$/, '');
    const key = crypto.pbkdf2Sync(password, 'saltysalt', 1003, 16, 'sha1');

    const cookies = [];
    for (const r of rows) {
      let value = r.value || '';
      if (!value && r.enc) {
        try {
          value = decryptCookie(Buffer.from(r.enc, 'hex'), r.host_key, key);
        } catch (e) {
          console.error(`skip ${r.host_key} ${r.name}: ${e.message}`);
          continue;
        }
      }
      const expires = r.expires_utc ? Math.floor(Number(r.expires_utc) / 1e6 - 11644473600) : -1;
      cookies.push({
        name: r.name,
        value,
        domain: r.host_key,
        path: r.path || '/',
        secure: !!r.is_secure,
        httpOnly: !!r.is_httponly,
        expires,
      });
    }
    if (cookies.length === 0) throw new Error('no CNKI cookies could be decrypted');

    fs.writeFileSync(OUT_FILE, JSON.stringify(cookies, null, 2) + '\n', { mode: 0o600 });
    fs.chmodSync(OUT_FILE, 0o600);
    const hasLogin = cookies.some((c) => c.name === 'Ecp_LoginStuts' && c.value);
    console.log(
      `wrote ${cookies.length} CNKI cookies to ${OUT_FILE}` +
        (hasLogin ? ' (Ecp_LoginStuts present)' : ' (warning: Ecp_LoginStuts missing)')
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

try {
  main();
} catch (e) {
  console.error(`extract-cookies failed: ${e.message}`);
  process.exitCode = 1;
}
