import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
export default defineConfig({
  build: {
    outDir: fileURLToPath(new URL('../../helios/studio/static/research-lab-build', import.meta.url)),
    emptyOutDir: true,
    lib: {
      entry: fileURLToPath(new URL('./src/research-lab.jsx', import.meta.url)),
      name: 'HeliosResearchLab', formats: ['iife'], fileName: () => 'research-lab.js'
    },
    minify: 'esbuild'
  },
  define: {'process.env.NODE_ENV': JSON.stringify('production')}
});
