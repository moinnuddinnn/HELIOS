import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
export default defineConfig({
  build: {
    outDir: fileURLToPath(new URL('../../helios/studio/static/task-explorer-build', import.meta.url)),
    emptyOutDir: true,
    lib: {
      entry: fileURLToPath(new URL('./src/task-explorer.jsx', import.meta.url)),
      name: 'HeliosTaskExplorer', formats: ['iife'], fileName: () => 'task-explorer.js'
    },
    minify: 'esbuild'
  },
  define: {'process.env.NODE_ENV': JSON.stringify('production')}
});
