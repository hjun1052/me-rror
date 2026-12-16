// Starts the Python API server (.venv) and Vite together; Ctrl+C stops both.
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';

const py = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
if (!existsSync(py)) {
  console.error('No .venv found. Run: npm run setup');
  process.exit(1);
}
const procs = [
  spawn(py, ['server/server.py'], { stdio: 'inherit' }),
  spawn('npx', ['vite', ...process.argv.slice(2)], { stdio: 'inherit', shell: process.platform === 'win32' }),
];
let stopping = false;
const stop = (code = 0) => {
  if (stopping) return;
  stopping = true;
  for (const p of procs) if (p.exitCode === null) p.kill('SIGTERM');
  setTimeout(() => process.exit(code), 300);
};
for (const p of procs) p.on('exit', (code) => stop(code ?? 0));
process.on('SIGINT', () => stop());
process.on('SIGTERM', () => stop());
