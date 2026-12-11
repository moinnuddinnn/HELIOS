import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
export default defineConfig({
  build: {
    outDir: fileURLToPath(new URL('../../helios/studio/static/command-centre-build', import.meta.url)),
    emptyOutDir: true,
    lib: {
      entry: fileURLToPath(new URL('./src/command-centre.jsx', import.meta.url)),
      name: 'HeliosCommandCentre', formats: ['iife'], fileName: () => 'command-centre.js'
    },
    minify: 'esbuild'
  },
  define: {'process.env.NODE_ENV': JSON.stringify('production')}
});
