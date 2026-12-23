import { defineConfig } from 'vite';
export default defineConfig({
  base: './',
  publicDir: false,
  build: { outDir: 'dist-gen3', rollupOptions: { input: 'lab.html' } },
});
