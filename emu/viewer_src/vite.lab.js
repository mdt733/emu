import { defineConfig } from 'vite';
export default defineConfig({
  base: './',
  publicDir: false,
  define: { 'import.meta.env.EMU_LOCAL_ACTORS': 'true' },
  build: { outDir: 'dist-gen3', rollupOptions: { input: 'lab.html' } },
});
