import { defineConfig } from 'vite';
import { existsSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const file = (name) => fileURLToPath(new URL(name, import.meta.url));

export default defineConfig(({ mode }) => {
  // prepare_showcase.py stages the reviewed policy for Pages. The Python
  // inspector always builds in isolation, even after a local Pages preview.
  const publish = mode !== 'inspector' && existsSync(file('public/showcase.json'));
  return {
    base: './',
    publicDir: publish ? 'public' : false,
    build: {
      rollupOptions: {
        input: publish ? [file('lab.html'), file('index.html')] : file('index.html'),
      },
    },
    plugins: publish ? [{
      name: 'terrain-lab-home',
      writeBundle({ dir }) {
        renameSync(join(dir, 'index.html'), join(dir, 'meadow.html'));
        renameSync(join(dir, 'lab.html'), join(dir, 'index.html'));
      },
    }] : [],
    optimizeDeps: { exclude: ['@mujoco/mujoco'] },
    server: { host: '127.0.0.1' },
    preview: { host: '127.0.0.1' },
  };
});
