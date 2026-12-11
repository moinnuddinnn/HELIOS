import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
export default defineConfig({
  build: {
    outDir: fileURLToPath(new URL('../../helios/studio/static/submit-workload-build', import.meta.url)),
    emptyOutDir: true,
    lib: {
      entry: fileURLToPath(new URL('./src/submit-workload.jsx', import.meta.url)),
      name: 'HeliosSubmitWorkload', formats: ['iife'], fileName: () => 'submit-workload.js'
    },
    minify: 'esbuild'
  },
  define: {'process.env.NODE_ENV': JSON.stringify('production')}
});
